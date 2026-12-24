# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Joint box-constrained ridge, with a projected-gradient KKT certificate."""

from dataclasses import dataclass
from math import isfinite

import torch
from torch import Tensor

from liteca.core.types import FitSystem, SolveResult


def _quadratic(system: FitSystem) -> tuple[Tensor, Tensor]:
    gram, rhs = system.gram, system.rhs
    if (
        not gram.is_floating_point()
        or not rhs.is_floating_point()
        or rhs.ndim != 1
        or gram.shape != (rhs.numel(), rhs.numel())
    ):
        raise ValueError("expected a floating square Gram matrix and vector rhs")
    matrix = gram.detach().to(device="cpu", dtype=torch.float64)
    target = rhs.detach().to(device="cpu", dtype=torch.float64)
    if not bool(torch.isfinite(matrix).all() and torch.isfinite(target).all()):
        raise ValueError("Gram and rhs must be finite")
    if target.numel():
        scale = max(float(matrix.abs().max()), 1e-30)
        tolerance = 64 * torch.finfo(torch.float64).eps * len(target) * scale
        if float((matrix - matrix.T).abs().max()) > tolerance:
            raise ValueError("Gram matrix must be symmetric")
        matrix = (matrix + matrix.T) * 0.5
        if float(torch.linalg.eigvalsh(matrix)[0]) < -tolerance:
            raise ValueError("Gram matrix must be positive semidefinite")
    return matrix, target


def _relative_kkt(
    matrix: Tensor, rhs: Tensor, point: Tensor, low: float, high: float
) -> float:
    gradient = matrix @ point - rhs
    violation = torch.where(point <= low, gradient.clamp_max(0), gradient)
    violation = torch.where(point >= high, gradient.clamp_min(0), violation)
    return float(violation.abs().max()) / max(float(rhs.abs().max()), 1e-30)


@dataclass(frozen=True)
class BoxRidgeSolver:
    """Coordinate descent on the coupled objective; clamp is only a warm start.

    The small system is solved in CPU FP64. A finite iteration budget can return
    converged=False; callers must check it before deploying coefficients.
    """

    max_iterations: int = 10000
    tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if type(self.max_iterations) is not int or self.max_iterations < 0:
            raise ValueError("max_iterations must be a nonnegative integer")
        if not isfinite(self.tolerance) or self.tolerance <= 0:
            raise ValueError("tolerance must be finite and positive")

    @torch.no_grad()
    def solve(
        self, system: FitSystem, *, bounds: tuple[float, float], ridge: float
    ) -> SolveResult:
        if len(bounds) != 2:
            raise ValueError("bounds must contain lower and upper values")
        low, high = bounds
        if not all(isfinite(v) for v in bounds) or low >= high:
            raise ValueError("bounds must be finite and ordered")
        if not isfinite(ridge) or ridge < 0:
            raise ValueError("ridge must be finite and nonnegative")
        gram, rhs = _quadratic(system)
        count = rhs.numel()
        if count == 0:
            return SolveResult((), True, 0.0)
        shift = ridge * float(gram.trace()) / count + 1e-30
        matrix = gram + shift * torch.eye(count, dtype=torch.float64)
        try:
            unconstrained = torch.linalg.solve(matrix, rhs)
        except RuntimeError:
            unconstrained = torch.linalg.lstsq(matrix, rhs[:, None]).solution[:, 0]
        point = unconstrained.clamp(low, high)
        if not bool(torch.isfinite(point).all()):
            point = torch.zeros_like(rhs).clamp(low, high)
        residual = _relative_kkt(matrix, rhs, point, low, high)
        iterations = 0
        while residual > self.tolerance and iterations < self.max_iterations:
            for i in range(count):
                diagonal = float(matrix[i, i])
                partial_rhs = float(
                    rhs[i] - matrix[i] @ point + matrix[i, i] * point[i]
                )
                if diagonal > 0:
                    point[i] = min(high, max(low, partial_rhs / diagonal))
                else:
                    point[i] = (
                        high
                        if partial_rhs > 0
                        else low
                        if partial_rhs < 0
                        else min(high, max(low, 0.0))
                    )
            iterations += 1
            residual = _relative_kkt(matrix, rhs, point, low, high)
        objective = float(point @ matrix @ point - 2 * rhs @ point)
        return SolveResult(
            tuple(float(value) for value in point),
            residual <= self.tolerance,
            residual,
            iterations,
            objective,
            shift,
        )
