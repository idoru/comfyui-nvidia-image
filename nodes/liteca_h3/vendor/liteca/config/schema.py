# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Immutable settings with explicit gate rank semantics."""

from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

from liteca.forecasters.registry import canonical_forecast

RankPolicyName = Literal["fixed", "auto", "auto_mono"]
AutoRankMode = Literal["mono", "free"]


@dataclass(frozen=True)
class LiteCaConfig:
    gate_rank: int = 1
    rank_scope: Literal["per_stream", "global"] = "per_stream"
    forecast: str = "taylor"
    max_order: int = 2
    warmup_steps: int = 3
    refresh_interval: int = 6
    correction: Literal["fixed", "ttc"] = "ttc"
    rank_policy: RankPolicyName = "fixed"
    coefficient_bounds: tuple[float, float] = (-5.0, 5.0)
    ridge: float = 0.1
    rank_tolerance: float = 0.02
    fit_min_gap: int = 1
    ema_alpha: float = 0.5
    auto_rank_mode: AutoRankMode = "mono"
    cache_precision: Literal["reference", "model"] = "reference"
    stream_ranks: Mapping[str, int] | tuple[tuple[str, int], ...] = ()
    basis_scope: Literal["shared", "per_stream"] = "shared"

    def __post_init__(self) -> None:
        for name, minimum in {
            "gate_rank": 0,
            "max_order": 0,
            "warmup_steps": 1,
            "refresh_interval": 1,
            "fit_min_gap": 1,
        }.items():
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        choices = {
            "rank_scope": ("per_stream", "global"),
            "correction": ("fixed", "ttc"),
            "rank_policy": get_args(RankPolicyName),
            "auto_rank_mode": get_args(AutoRankMode),
            "cache_precision": ("reference", "model"),
            "basis_scope": ("shared", "per_stream"),
        }
        for name, allowed in choices.items():
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        object.__setattr__(self, "forecast", canonical_forecast(self.forecast))
        ranks = self.stream_ranks
        if isinstance(ranks, Mapping):
            ranks = tuple(ranks.items())
        if not isinstance(ranks, tuple) or any(
            not isinstance(item, tuple)
            or len(item) != 2
            or not isinstance(item[0], str)
            or not item[0]
            or type(item[1]) is not int
            or item[1] < 0
            for item in ranks
        ):
            raise ValueError(
                "stream_ranks must map stream names to nonnegative integers"
            )
        if len(dict(ranks)) != len(ranks):
            raise ValueError("stream_ranks contains a duplicate stream name")
        if self.rank_scope == "global" and (ranks or self.basis_scope != "shared"):
            raise ValueError(
                "stream_ranks and separate bases require rank_scope='per_stream'"
            )
        object.__setattr__(self, "stream_ranks", tuple(sorted(ranks)))
        if self.rank_policy != "fixed" and self.correction != "ttc":
            raise ValueError("automatic rank selection requires TTC")
        if self.rank_policy != "auto" and self.auto_rank_mode != "mono":
            raise ValueError("auto_rank_mode requires rank_policy='auto'")
        if not isfinite(self.ema_alpha) or not 0 < self.ema_alpha <= 1:
            raise ValueError("ema_alpha must be in (0, 1]")
        if (
            not isinstance(self.coefficient_bounds, tuple)
            or len(self.coefficient_bounds) != 2
        ):
            raise ValueError("coefficient_bounds must be a pair")
        low, high = self.coefficient_bounds
        if (
            not all(isfinite(v) for v in (low, high))
            or not low <= 0 <= 1 <= high
            or low >= high
        ):
            raise ValueError(
                "bounds must be finite, ordered and include "
                "initial coefficients 0 and 1"
            )
        if any(not isfinite(v) or v < 0 for v in (self.ridge, self.rank_tolerance)):
            raise ValueError("ridge and tolerance must be finite and nonnegative")
