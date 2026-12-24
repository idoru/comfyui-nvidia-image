# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Taylor divided-difference extrapolation."""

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
    result = derivatives[0].clone()
    for degree, derivative in enumerate(derivatives[1:], 1):
        result = result + derivative * (lag**degree / factorial(degree))
    return result
