# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Pure prefix selection; no history access or readout calls."""

from dataclasses import dataclass, field
from math import isfinite
from typing import get_args

from liteca.config import AutoRankMode, RankPolicyName


@dataclass(frozen=True)
class FixedRank:
    def select(self, errors: tuple[float, ...], previous: int) -> int:
        return previous


@dataclass(frozen=True)
class AutoRank:
    """Select a fitted prefix from the previous anchor's validation scores."""

    tolerance: float = 0.02
    mode: AutoRankMode = field(default="mono", kw_only=True)

    def __post_init__(self) -> None:
        if self.mode not in get_args(AutoRankMode):
            raise ValueError("auto rank mode must be 'mono' or 'free'")
        if not isfinite(self.tolerance) or self.tolerance < 0:
            raise ValueError("tolerance must be finite and nonnegative")

    def select(self, errors: tuple[float, ...], previous: int) -> int:
        if not errors or any(not isfinite(e) or e < 0 for e in errors):
            raise ValueError("errors must be finite and nonnegative")
        if type(previous) is not int or not 0 <= previous < len(errors):
            raise ValueError("previous rank is outside candidate range")
        base = errors[0]
        scores = tuple(e / base if base > 0 else 1.0 for e in errors)
        threshold = min(scores) + self.tolerance
        free_rank = next(k for k, score in enumerate(scores) if score <= threshold)
        return min(previous, free_rank) if self.mode == "mono" else free_rank


@dataclass(frozen=True)
class AutoMonoRank(AutoRank):
    """Compatibility entry point for monotone auto rank."""

    mode: AutoRankMode = field(default="mono", init=False)


def create_rank_policy(
    policy: RankPolicyName, *, mode: AutoRankMode = "mono", tolerance: float = 0.02
) -> FixedRank | AutoRank:
    if policy == "fixed":
        return FixedRank()
    if policy == "auto_mono":
        return AutoMonoRank(tolerance=tolerance)
    if policy == "auto":
        return AutoRank(mode=mode, tolerance=tolerance)
    raise ValueError(f"unknown rank policy: {policy!r}")
