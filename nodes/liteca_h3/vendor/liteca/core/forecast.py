# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Linear history prediction and per-node gate transport."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import isfinite
from typing import Literal

import torch
from torch import Tensor

from liteca.core.types import HistoryView, Prediction, Query
from liteca.forecasters._common import ForecastOptions
from liteca.forecasters.registry import (
    SeriesForecast,
    canonical_forecast,
    resolve_forecast,
)


def _validate_options(
    max_order: int,
    warmup_steps: int,
    method: str,
    scale: float,
    ema_alpha: float,
    compute_dtype: torch.dtype,
) -> SeriesForecast:
    forecast = resolve_forecast(method)
    if not isfinite(ema_alpha) or not 0 < ema_alpha <= 1:
        raise ValueError("ema_alpha must be in (0, 1]")
    if type(max_order) is not int or max_order < 0:
        raise ValueError("max_order must be a nonnegative integer")
    if type(warmup_steps) is not int or warmup_steps < 1:
        raise ValueError("warmup_steps must be a positive integer")
    if not isfinite(scale) or scale <= 0:
        raise ValueError("Hermite scale must be finite and positive")
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("forecast computation requires float32 or float64")
    return forecast


def _validate_steps(steps: tuple[int, ...], query: int) -> None:
    if not steps or any(type(step) is not int or step < 0 for step in steps):
        raise ValueError("provide nonnegative integer anchor steps")
    if any(right <= left for left, right in zip(steps, steps[1:])):
        raise ValueError("anchor steps must strictly increase")
    if type(query) is not int or query < steps[-1]:
        raise ValueError("query must be an integer at or after the last anchor")


def _forecast_series(
    values: Sequence[Tensor],
    steps: tuple[int, ...],
    query: int,
    forecast: SeriesForecast,
    options: ForecastOptions,
) -> Tensor:
    if query == steps[-1]:
        return values[-1].clone()
    return forecast(values, steps, query, options)


@torch.no_grad()
def forecast_weights(
    steps: Sequence[int],
    query: int,
    *,
    max_order: int,
    warmup_steps: int,
    method: str = "taylor",
    scale: float = 0.5,
    ema_alpha: float = 0.5,
) -> tuple[float, ...]:
    """FP64 scalar weights for the same host predictor; exact reuse at zero lag."""
    steps = tuple(steps)
    _validate_steps(steps, query)
    forecast = _validate_options(
        max_order, warmup_steps, method, scale, ema_alpha, torch.float64
    )
    identity = torch.eye(len(steps), dtype=torch.float64)
    result = _forecast_series(
        tuple(identity.unbind(0)),
        steps,
        query,
        forecast,
        ForecastOptions(max_order, warmup_steps, scale, ema_alpha),
    )
    return tuple(result.tolist())


@torch.no_grad()
def forecast_tensors(
    values: Sequence[Tensor],
    steps: Sequence[int],
    query: int,
    *,
    max_order: int,
    warmup_steps: int,
    method: str = "taylor",
    scale: float = 0.5,
    arithmetic: Literal["differences", "weights"] = "differences",
    compute_dtype: torch.dtype = torch.float32,
    ema_alpha: float = 0.5,
) -> Tensor:
    """Predict without mutating inputs; return the explicit computation dtype.

    Differences and FP64-weight combination are algebraically equivalent but
    can round differently. Neither profile claims cross-model historical parity.
    """
    values, steps = tuple(values), tuple(steps)
    _validate_steps(steps, query)
    forecast = _validate_options(
        max_order, warmup_steps, method, scale, ema_alpha, compute_dtype
    )
    if arithmetic not in ("differences", "weights"):
        raise ValueError("unknown arithmetic profile")
    if len(values) != len(steps) or any(
        not isinstance(value, Tensor) for value in values
    ):
        raise ValueError("one tensor is required per anchor")
    reference = values[-1]
    for value in values:
        if (
            not value.is_floating_point()
            or value.shape != reference.shape
            or value.device != reference.device
            or not bool(torch.isfinite(value).all())
        ):
            raise ValueError(
                "forecast tensors must be finite and share shape and device"
            )
    converted = tuple(value.to(compute_dtype) for value in values)
    if arithmetic == "differences":
        return _forecast_series(
            converted,
            steps,
            query,
            forecast,
            ForecastOptions(max_order, warmup_steps, scale, ema_alpha),
        )
    weights = forecast_weights(
        steps,
        query,
        max_order=max_order,
        warmup_steps=warmup_steps,
        method=method,
        scale=scale,
        ema_alpha=ema_alpha,
    )
    result = torch.zeros_like(converted[-1])
    for weight, value in zip(weights, converted, strict=True):
        result.add_(value * weight)
    return result


@dataclass(frozen=True)
class Forecaster:
    """Forecast the base residual and all transported directions together."""

    max_order: int = 2
    warmup_steps: int = 3
    scale: float = 0.5
    arithmetic: Literal["differences", "weights"] = "differences"
    compute_dtype: torch.dtype = torch.float32
    method: str = field(default="taylor", kw_only=True)
    ema_alpha: float = field(default=0.5, kw_only=True)

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", canonical_forecast(self.method))
        _validate_options(
            self.max_order,
            self.warmup_steps,
            self.method,
            self.scale,
            self.ema_alpha,
            self.compute_dtype,
        )
        if self.arithmetic not in ("differences", "weights"):
            raise ValueError("unknown arithmetic profile")

    @torch.no_grad()
    def predict(
        self, history: HistoryView, query: Query, hidden_in: Tensor
    ) -> Prediction:
        nodes = history.nodes
        if not nodes:
            raise ValueError("prediction requires an anchor")
        count = len(nodes[-1].banks)
        if (
            not hidden_in.is_floating_point()
            or not bool(torch.isfinite(hidden_in).all())
            or query.alpha.shape != (count,)
            or not query.alpha.is_floating_point()
            or query.alpha.device != hidden_in.device
            or not bool(torch.isfinite(query.alpha).all())
        ):
            raise ValueError("invalid region input or query coordinates")
        for node in nodes:
            if (
                node.alpha.shape != (count,)
                or len(node.banks) != count
                or not node.alpha.is_floating_point()
                or node.alpha.device != hidden_in.device
                or not bool(torch.isfinite(node.alpha).all())
            ):
                raise ValueError("all nodes must share the correction layout")
            if any(
                value.shape != hidden_in.shape or value.device != hidden_in.device
                for value in (node.residual, *node.banks)
            ):
                raise ValueError(
                    "cache nodes must match the region input shape and device"
                )
        steps = tuple(node.step for node in nodes)
        options = dict(
            max_order=self.max_order,
            warmup_steps=self.warmup_steps,
            method=self.method,
            scale=self.scale,
            arithmetic=self.arithmetic,
            compute_dtype=self.compute_dtype,
            ema_alpha=self.ema_alpha,
        )
        residual = forecast_tensors(
            tuple(node.residual for node in nodes), steps, query.step, **options
        )
        directions = []
        for k in range(count):
            values = tuple(
                (
                    query.alpha[k].to(self.compute_dtype)
                    - node.alpha[k].to(self.compute_dtype)
                )
                * node.banks[k].to(self.compute_dtype)
                for node in nodes
            )
            directions.append(forecast_tensors(values, steps, query.step, **options))
        return Prediction(
            hidden_in.to(self.compute_dtype) + residual, tuple(directions)
        )


@dataclass(frozen=True)
class TaylorForecaster(Forecaster):
    """Taylor series forecaster."""

    method: str = field(default="taylor", init=False)


@dataclass(frozen=True)
class HermiteForecaster(Forecaster):
    """Scaled Hermite polynomial forecaster."""

    method: str = field(default="hermite", init=False)


# Preserve the earlier class names for existing Python callers.
TaylorSeerForecaster = TaylorForecaster
HiCacheForecaster = HermiteForecaster
