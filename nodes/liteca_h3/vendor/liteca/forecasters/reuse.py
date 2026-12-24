# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Reuse the latest cached anchor without extrapolation."""

from collections.abc import Sequence

from torch import Tensor

from liteca.forecasters._common import ForecastOptions


def forecast(
    values: Sequence[Tensor],
    _steps: tuple[int, ...],
    _query: int,
    _options: ForecastOptions,
) -> Tensor:
    return values[-1].clone()
