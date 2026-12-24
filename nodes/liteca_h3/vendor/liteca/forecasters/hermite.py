# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Scaled Hermite reweighting of Taylor increments."""

from collections.abc import Sequence
from math import factorial

from torch import Tensor

from liteca.forecasters._common import ForecastOptions, divided_differences


def forecast(
    values: Sequence[Tensor],
    steps: tuple[int, ...],
    query: int,
    options: ForecastOptions,
) -> Tensor:
    derivatives = divided_differences(
        values, steps, options.max_order, options.warmup_steps
    )
    lag = query - steps[-1]
    scale = options.scale
    result = derivatives[0].clone()
    previous_taylor = derivatives[0]
    x, h_previous, h_current = lag * scale, 1.0, 2.0 * lag * scale
    for degree, derivative in enumerate(derivatives[1:], 1):
        current_taylor = previous_taylor + derivative * (
            lag**degree / factorial(degree)
        )
        polynomial = (
            h_current
            if degree == 1
            else 2 * x * h_current - 2 * (degree - 1) * h_previous
        )
        factor = polynomial * scale**degree / lag**degree
        result.add_(current_taylor - previous_taylor, alpha=factor)
        previous_taylor = current_taylor
        if degree >= 2:
            h_previous, h_current = h_current, polynomial
    return result
