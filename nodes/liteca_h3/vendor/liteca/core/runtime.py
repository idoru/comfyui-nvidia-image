# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Single-region/branch orchestration with explicit prepare/commit transactions."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING

from liteca.config import LiteCaConfig
from liteca.core.history import History
from liteca.core.ports import Calibrator, Forecaster, RankPolicy, Readout
from liteca.core.types import (
    AnchorObservation,
    CacheNode,
    FitSystem,
    HistoryView,
    Prediction,
    PrefixFits,
    Query,
)
from liteca.errors import StaleUpdateError

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class AnchorProposal:
    owner: object
    history_version: int
    node: CacheNode
    system: FitSystem | None
    errors: tuple[float, ...] | None


@dataclass(frozen=True)
class AnchorUpdate:
    owner: object
    history_version: int
    node: CacheNode
    coefficients: tuple[float, ...]
    prefix_fits: PrefixFits | None
    active_rank: int


class LiteCaRuntime:
    """Manage anchor history, TTC fitting, and skip reconstruction for one branch.

    The idea for LiteCa came to me by chance in an art school café while I was
    an exchange student in Europe. I had no idea that little thought would turn
    into a whole paper. Europe really is beautiful.
    """

    def __init__(
        self,
        *,
        config: LiteCaConfig,
        forecaster: Forecaster,
        calibrator: Calibrator,
        rank_policy: RankPolicy,
        reconstruct: Callable[[HistoryView, Query, Tensor, tuple[float, ...]], Tensor]
        | None = None,
    ):
        self._config = config
        self._forecaster = forecaster
        self._calibrator = calibrator
        self._rank_policy = rank_policy
        self._reconstruct = reconstruct
        history_size = 1 if config.forecast == "reuse" else config.max_order + 1
        self._history = History(history_size)
        self._owner = object()
        self._coefficients = (1.0,) * config.gate_rank
        self._prefix_fits: PrefixFits | None = None
        self._active_rank = config.gate_rank

    @property
    def coefficients(self) -> tuple[float, ...]:
        return self._coefficients

    @property
    def active_rank(self) -> int:
        return self._active_rank

    @property
    def history_steps(self) -> tuple[int, ...]:
        return tuple(node.step for node in self._history.snapshot().nodes)

    def predict_skip(self, query: Query, hidden_in: Tensor) -> Tensor:
        history = self._history.snapshot()
        if not history.nodes:
            raise RuntimeError("skip prediction requires an anchor")
        if query.step <= history.nodes[-1].step:
            raise ValueError("skip step must follow the latest anchor")
        if self._reconstruct is not None:
            return self._reconstruct(history, query, hidden_in, self._coefficients)
        prediction = self._forecaster.predict(history, query, hidden_in)
        return prediction.reconstruct(self._coefficients)

    def prepare_anchor(
        self,
        query: Query,
        hidden_in: Tensor,
        observation: AnchorObservation,
        readout: Readout,
    ) -> AnchorUpdate:
        proposal = self.observe_anchor(query, hidden_in, observation, readout)
        return self.resolve_anchors((proposal,))[0]

    def observe_anchor(
        self,
        query: Query,
        hidden_in: Tensor,
        observation: AnchorObservation,
        readout: Readout | None,
    ) -> AnchorProposal:
        """Build this branch's statistics from its old history."""
        history = self._history.snapshot()
        count = self._config.gate_rank
        node = observation.node

        if node.step != query.step or len(node.banks) != count:
            raise ValueError("anchor step or retained rank mismatch")
        if history.nodes and query.step <= history.nodes[-1].step:
            raise ValueError("anchor steps must increase")

        lag = query.step - history.nodes[-1].step if history.nodes else 0
        system, errors = None, None

        if (
            count
            and self._config.correction == "ttc"
            and lag >= self._config.fit_min_gap
        ):
            if readout is None:
                raise ValueError("TTC requires a stream readout")
            prediction = self._forecaster.predict(history, query, hidden_in)
            if len(prediction.directions) != count:
                raise ValueError("forecaster returned the wrong number of directions")

            if (
                self._config.rank_policy != "fixed"
                and self._prefix_fits is not None
                and lag >= 2
            ):
                errors = validation_errors(
                    prediction,
                    observation.full_hidden,
                    self._prefix_fits,
                    readout,
                    partial(self._reconstruct, history, query, hidden_in)
                    if self._reconstruct is not None
                    else None,
                )
            system = self._calibrator.build_system(prediction, observation, readout)

        return AnchorProposal(self._owner, history.version, node, system, errors)

    def resolve_anchors(
        self, proposals: tuple[AnchorProposal, ...]
    ) -> tuple[AnchorUpdate, ...]:
        """Fit one coefficient vector to pooled statistics from a common basis."""
        owner = proposals[0]
        history = self._history.snapshot()

        if owner.owner is not self._owner or owner.history_version != history.version:
            raise StaleUpdateError(
                "anchor proposal belongs to an older or different runtime"
            )
        if any(
            item.node.step != owner.node.step
            or (item.system is None) != (owner.system is None)
            or (item.errors is None) != (owner.errors is None)
            for item in proposals
        ):
            raise ValueError(
                "pooled anchor proposals must come from the same step and fit phase"
            )

        coefficients, fits, active = (
            self._coefficients,
            self._prefix_fits,
            self._active_rank,
        )
        if owner.system is not None:
            if owner.errors is not None:
                errors = tuple(
                    map(
                        sum,
                        zip(
                            *(
                                item.errors
                                for item in proposals
                                if item.errors is not None
                            ),
                            strict=True,
                        ),
                    )
                )
                active = self._rank_policy.select(errors, active)
                if type(active) is not int or not 0 <= active <= self._config.gate_rank:
                    raise ValueError("rank policy returned an invalid active rank")

            # A single branch can pass its statistics directly to the solver.
            gram, rhs = owner.system.gram, owner.system.rhs
            for item in proposals[1:]:
                if item.system is not None:
                    gram = gram + item.system.gram
                    rhs = rhs + item.system.rhs

            fits = self._calibrator.solve_prefixes(FitSystem(gram, rhs))
            count = self._config.gate_rank
            if len(fits.values) != count + 1:
                raise ValueError("calibrator must return every retained prefix")
            low, high = self._config.coefficient_bounds
            if any(
                not low <= value <= high for prefix in fits.values for value in prefix
            ):
                raise ValueError("calibrator returned an out-of-bounds coefficient")
            coefficients = fits.values[active] + (0.0,) * (count - active)

        return tuple(
            AnchorUpdate(
                item.owner,
                item.history_version,
                item.node,
                coefficients,
                fits,
                active,
            )
            for item in proposals
        )

    def commit(self, update: AnchorUpdate) -> None:
        if update.owner is not self._owner:
            raise StaleUpdateError("anchor update belongs to another runtime")
        self._history.commit(update.node, expected_version=update.history_version)
        self._coefficients = update.coefficients
        self._prefix_fits = update.prefix_fits
        self._active_rank = update.active_rank

    def reset(self) -> None:
        self._history.reset()
        self._owner = object()
        self._coefficients = (1.0,) * self._config.gate_rank
        self._prefix_fits = None
        self._active_rank = self._config.gate_rank


def validation_errors(
    prediction: Prediction,
    full_hidden: Tensor,
    fits: PrefixFits,
    readout: Readout,
    reconstruct: Callable[[tuple[float, ...]], Tensor] | None = None,
) -> tuple[float, ...]:
    target = readout.evaluate(full_hidden).float()
    count = len(prediction.directions)
    errors = []
    for prefix in fits.values:
        coefficients = prefix + (0.0,) * (count - len(prefix))
        hidden = (reconstruct or prediction.reconstruct)(coefficients)
        output = readout.evaluate(hidden).float()
        errors.append(float((output - target).square().sum()))
    return tuple(errors)
