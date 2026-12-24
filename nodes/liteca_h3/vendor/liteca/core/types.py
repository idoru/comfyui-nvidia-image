# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Frozen transfer objects; tensor ownership is the producer's responsibility."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor


@dataclass(frozen=True)
class Query:
    step: int
    alpha: Tensor


@dataclass(frozen=True)
class CacheNode:
    step: int
    alpha: Tensor
    residual: Tensor
    banks: tuple[Tensor, ...]


@dataclass(frozen=True)
class HistoryView:
    version: int
    nodes: tuple[CacheNode, ...]


@dataclass(frozen=True)
class Prediction:
    hidden_base: Tensor
    directions: tuple[Tensor, ...]

    def reconstruct(self, coefficients: tuple[float, ...]) -> Tensor:
        if len(coefficients) != len(self.directions):
            raise ValueError("one coefficient is required per direction")
        result = self.hidden_base
        for coefficient, direction in zip(coefficients, self.directions, strict=True):
            result = result + coefficient * direction
        return result


@dataclass(frozen=True)
class AnchorObservation:
    full_hidden: Tensor
    node: CacheNode


@dataclass(frozen=True)
class PrefixFits:
    values: tuple[tuple[float, ...], ...]
    diagnostics: tuple[SolveResult, ...] = ()  # prefixes 1..K; prefix 0 needs no solve

    def __post_init__(self) -> None:
        if not self.values:
            raise ValueError("prefix fits must include K=0")
        for size, coefficients in enumerate(self.values):
            if len(coefficients) != size or any(not isfinite(v) for v in coefficients):
                raise ValueError("prefix K must contain K finite coefficients")


@dataclass(frozen=True)
class FitSystem:
    gram: Tensor
    rhs: Tensor


@dataclass(frozen=True)
class SolveResult:
    coefficients: tuple[float, ...]
    converged: bool
    relative_kkt_residual: float
    iterations: int = 0
    objective: float = 0.0
    ridge_shift: float = 0.0
