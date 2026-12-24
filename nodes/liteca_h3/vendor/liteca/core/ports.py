# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Typed lower-layer interfaces."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from liteca.core.types import (
    AnchorObservation,
    FitSystem,
    HistoryView,
    Prediction,
    PrefixFits,
    Query,
)

if TYPE_CHECKING:
    from torch import Tensor


class Forecaster(Protocol):
    def predict(
        self, history: HistoryView, query: Query, hidden_in: Tensor
    ) -> Prediction: ...


class Readout(Protocol):
    def evaluate(self, hidden: Tensor) -> Tensor: ...
    def jvp_at(self, full_hidden: Tensor, direction: Tensor) -> Tensor: ...


class Calibrator(Protocol):
    def build_system(
        self, prediction: Prediction, observation: AnchorObservation, readout: Readout
    ) -> FitSystem: ...
    def solve_prefixes(self, system: FitSystem) -> PrefixFits: ...


class RankPolicy(Protocol):
    def select(self, errors: tuple[float, ...], previous: int) -> int: ...
