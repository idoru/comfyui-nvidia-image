# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Reference arithmetic for the weighted and tensor history predictors."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import factorial
from typing import Literal

import torch
from torch import Tensor

from liteca.core.forecast import Forecaster, forecast_tensors, forecast_weights
from liteca.core.types import CacheNode, HistoryView, Prediction, Query
from liteca.forecasters._common import divided_differences

Precision = Literal["weighted", "tensor", "packed"]


@torch.no_grad()
def reference_basis(
    table: tuple[Tensor, ...],
    rank: int,
    precision: Precision,
    order: tuple[int, ...] | None,
) -> tuple[Tensor, tuple[tuple[Tensor, ...], ...]]:
    gates = torch.stack([gate.squeeze(1) for gate in table], dim=1)
    if order is not None:
        gates = gates[:, order]
    values = gates.float()
    centered = (values - values.mean(0)).flatten(1)
    gram = (centered @ centered.T).double()
    eigenvalues, eigenvectors = torch.linalg.eigh(gram)
    weights = centered.new_zeros((rank, centered.shape[1]))

    if precision == "weighted":
        threshold = max(float(gram.trace()) * 1e-10, 1e-20)
        chosen = [
            i
            for i in range(
                len(eigenvalues) - 1, max(-1, len(eigenvalues) - rank - 1), -1
            )
            if float(eigenvalues[i]) > threshold
        ]
        for column, index in enumerate(chosen):
            weights[column] = (
                eigenvectors[:, index].float()
                @ centered
                / float(eigenvalues[index]) ** 0.5
            )
        coordinates = centered @ weights.T
        weights = weights.to(gates.dtype)
    else:
        chosen = torch.argsort(eigenvalues, descending=True)[:rank]
        singular = eigenvalues[chosen].clamp_min(0).sqrt()
        vectors = eigenvectors[:, chosen]
        coordinates = (vectors * singular[None]).float()
        live = singular > 0
        weights[live.nonzero().flatten()] = (
            centered.double().T @ vectors[:, live] / singular[live][None]
        ).T.float()
        if len(chosen) < rank:
            coordinates = torch.nn.functional.pad(coordinates, (0, rank - len(chosen)))

    weights = weights.reshape(rank, *gates.shape[1:])
    if order is not None:
        weights = weights[:, sorted(range(len(order)), key=order.__getitem__)]
    return coordinates, tuple(
        tuple(weight[:, None].unbind(0)) for weight in weights.unbind(1)
    )


@dataclass(frozen=True)
class ReferenceForecaster:
    """Share prediction and scheduling while retaining the original cast points."""

    forecaster: Forecaster
    precision: Precision

    def _nodes(self, history: HistoryView) -> tuple[CacheNode, ...]:
        nodes = history.nodes
        if not nodes:
            raise ValueError("prediction requires an anchor")
        if self.precision == "weighted":
            # Retain the last pre-ramp anchor even if the schedule skipped
            # the timestep immediately before the order ramp.
            ramp = self.forecaster.warmup_steps - 1
            start = sum(node.step < ramp for node in nodes)
            nodes = nodes[max(0, start - 1) :]
        return nodes

    def _weights(self, steps: tuple[int, ...], query: int) -> tuple[float, ...]:
        f = self.forecaster
        return forecast_weights(
            steps,
            query,
            max_order=f.max_order,
            warmup_steps=f.warmup_steps,
            method=f.method,
            scale=f.scale,
            ema_alpha=f.ema_alpha,
        )

    def _forecast(
        self, values: Sequence[Tensor], steps: tuple[int, ...], query: int
    ) -> Tensor:
        f = self.forecaster
        if f.method not in ("taylor", "hermite"):
            return forecast_tensors(
                values,
                steps,
                query,
                max_order=f.max_order,
                warmup_steps=f.warmup_steps,
                method=f.method,
                scale=f.scale,
                ema_alpha=f.ema_alpha,
            )
        if self.precision == "weighted":
            return sum(
                w * value
                for w, value in zip(self._weights(steps, query), values, strict=True)
            )
        derivatives = divided_differences(values, steps, f.max_order, f.warmup_steps)
        lag = query - steps[-1]
        result = derivatives[0]
        if f.method == "taylor":
            for degree, derivative in enumerate(derivatives[1:], 1):
                result = result + derivative * (lag**degree) / float(factorial(degree))
            return result
        if lag == 0:
            return result
        output = result.clone()
        x = lag * f.scale
        previous, polynomial = 1.0, 2.0 * x
        for degree, derivative in enumerate(derivatives[1:], 1):
            current = result + derivative * (lag**degree) / float(factorial(degree))
            if degree > 1:
                previous, polynomial = (
                    polynomial,
                    2.0 * x * polynomial - 2.0 * (degree - 1) * previous,
                )
            output.add_(
                current - result, alpha=polynomial * f.scale**degree / lag**degree
            )
            result = current
        return output

    def _base(
        self, nodes: tuple[CacheNode, ...], steps: tuple[int, ...], step: int
    ) -> Tensor:
        residual = self._forecast(
            [node.residual.float() for node in nodes], steps, step
        )
        return (
            residual.to(nodes[-1].residual.dtype)
            if self.precision == "weighted"
            else residual
        )

    def _directions(
        self, nodes: tuple[CacheNode, ...], steps: tuple[int, ...], query: Query
    ) -> tuple[Tensor, ...]:
        result = []
        for index in range(len(nodes[-1].banks)):
            parts = [
                node.banks[index].float() * (query.alpha[index] - node.alpha[index])
                for node in nodes
            ]
            direction = self._forecast(parts, steps, query.step)
            if self.precision == "weighted":
                direction = direction.to(nodes[-1].residual.dtype)
            result.append(direction)
        return tuple(result)

    def predict(self, history: HistoryView, query: Query, image: Tensor) -> Prediction:
        nodes = self._nodes(history)
        steps = tuple(node.step for node in nodes)
        residual = self._base(nodes, steps, query.step)
        base = (
            image.float() + residual
            if self.precision == "packed"
            else image + residual.to(image.dtype)
        )
        return Prediction(base, self._directions(nodes, steps, query))

    def reconstruct(
        self,
        history: HistoryView,
        query: Query,
        image: Tensor,
        coefficients: tuple[float, ...],
    ) -> Tensor:
        nodes = self._nodes(history)
        steps = tuple(node.step for node in nodes)
        residual = self._base(nodes, steps, query.step)
        if self.precision != "weighted":
            if any(coefficients):
                for coefficient, direction in zip(
                    coefficients, self._directions(nodes, steps, query), strict=True
                ):
                    residual = residual + coefficient * direction
            return image + residual.to(image.dtype)

        base = image + residual
        if not any(coefficients):
            return base
        parts = []
        for node in nodes:
            scales = query.alpha.new_tensor(coefficients) * (query.alpha - node.alpha)
            contribution = torch.zeros_like(base, dtype=torch.float32)
            for bank, scale in zip(node.banks, scales, strict=True):
                contribution.add_(bank.float() * scale)
            parts.append(contribution)
        return base + self._forecast(parts, steps, query.step).to(base.dtype)


@torch.no_grad()
def pooled_reference_basis(
    groups: tuple[Tensor, ...], rank: int
) -> tuple[Tensor, tuple[Tensor, ...]]:
    """Calculate a shared temporal basis from separately centered gate groups."""
    if rank == 0:
        return groups[0].new_empty((groups[0].shape[0], 0)), tuple(
            group.new_empty((0, *group.shape[1:])) for group in groups
        )
    centered = tuple((group - group.mean(0)).flatten(1).double() for group in groups)
    gram = sum(group @ group.T for group in centered)
    values, vectors = torch.linalg.eigh(gram)
    live = min(rank, len(values))
    singular = values[-live:].flip(0).clamp_min(0).sqrt()
    temporal = vectors[:, -live:].flip(1)
    denominator = torch.where(singular > 0, singular, torch.inf)
    weights = tuple(
        ((temporal.T @ group) / denominator[:, None])
        .reshape(live, *source.shape[1:])
        .float()
        for group, source in zip(centered, groups, strict=True)
    )
    coordinates = (temporal * singular).float()
    if live < rank:
        coordinates = torch.nn.functional.pad(coordinates, (0, rank - live))
        weights = tuple(
            torch.cat((weight, weight.new_zeros((rank - live, *weight.shape[1:]))))
            for weight in weights
        )
    return coordinates, weights
