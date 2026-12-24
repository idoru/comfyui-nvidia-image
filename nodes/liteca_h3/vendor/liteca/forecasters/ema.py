# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Exponential moving average over the retained anchors."""

from collections.abc import Sequence

from torch import Tensor

from liteca.forecasters._common import ForecastOptions


def forecast(
    values: Sequence[Tensor],
    steps: tuple[int, ...],
    query: int,
    options: ForecastOptions,
) -> Tensor:
    recent = values[-(options.max_order + 1) :]
    smoothed = recent[0].clone()
    for value in recent[1:]:
        smoothed.lerp_(value, options.ema_alpha)
    return smoothed
