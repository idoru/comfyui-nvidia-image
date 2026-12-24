# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""The explicit mapping of forecast names to tensor-history methods."""

from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType

from torch import Tensor

from liteca.forecasters._common import ForecastOptions
from liteca.forecasters.ema import forecast as ema
from liteca.forecasters.hermite import forecast as hermite
from liteca.forecasters.reuse import forecast as reuse
from liteca.forecasters.taylor import forecast as taylor

SeriesForecast = Callable[
    [Sequence[Tensor], tuple[int, ...], int, ForecastOptions], Tensor
]

FORECAST_METHODS: Mapping[str, SeriesForecast] = MappingProxyType(
    {
        "taylor": taylor,
        "hermite": hermite,
        "ema": ema,
        "reuse": reuse,
    }
)


_LEGACY_FORECAST_NAMES = {
    "taylorseer": "taylor",
    "hicache": "hermite",
}


def canonical_forecast(name: str) -> str:
    """Accept historical config values and return the current method name."""
    if not isinstance(name, str):
        raise ValueError(f"unknown forecast method: {name!r}")
    canonical = _LEGACY_FORECAST_NAMES.get(name, name)
    if canonical not in FORECAST_METHODS:
        raise ValueError(f"unknown forecast method: {name!r}")
    return canonical


def resolve_forecast(name: str) -> SeriesForecast:
    return FORECAST_METHODS[canonical_forecast(name)]
