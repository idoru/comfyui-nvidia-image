# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Forecast options and divided differences shared by Taylor and Hermite."""

from collections.abc import Sequence
from dataclasses import dataclass

from torch import Tensor


@dataclass(frozen=True)
class ForecastOptions:
    max_order: int
    warmup_steps: int
    scale: float
    ema_alpha: float


def divided_differences(
    values: Sequence[Tensor], steps: tuple[int, ...], order: int, warmup: int
) -> list[Tensor]:
    # A derivative of degree j exists only if the j-th newest anchor passed warmup.
    current, current_steps = list(values), steps
    result = [current[-1]]
    for degree in range(1, min(order, len(steps) - 1) + 1):
        if steps[-degree] < warmup - 1:
            break
        current = [
            (right - left) / (b - a)
            for left, right, a, b in zip(
                current, current[1:], current_steps, current_steps[1:]
            )
        ]
        current_steps = current_steps[1:]
        result.append(current[-1])
    return result
