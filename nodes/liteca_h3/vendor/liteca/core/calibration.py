# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Anchor-only readout JVP Gram construction and certified nested fits."""

from dataclasses import dataclass, field
from math import isfinite

import torch
from torch import Tensor

from liteca.core.ports import Readout
from liteca.core.solver import BoxRidgeSolver
from liteca.core.types import AnchorObservation, FitSystem, Prediction, PrefixFits
from liteca.errors import NumericalConvergenceError


def _finite_tensor(value: Tensor, *, shape: torch.Size, device: torch.device) -> None:
    if (
        not value.is_floating_point()
        or value.shape != shape
        or value.device != device
        or not bool(torch.isfinite(value).all())
    ):
        raise ValueError("readout tensors must be finite and share shape and device")


@dataclass(frozen=True)
class TTCCalibrator:
    bounds: tuple[float, float] = (-5.0, 5.0)
    ridge: float = 0.1
    compute_dtype: torch.dtype = torch.float32
    solver: BoxRidgeSolver = field(default_factory=BoxRidgeSolver)
    gram_dtype: torch.dtype = torch.float64

    def __post_init__(self) -> None:
        if (
            len(self.bounds) != 2
            or not all(isfinite(v) for v in self.bounds)
            or self.bounds[0] >= self.bounds[1]
        ):
            raise ValueError("coefficient bounds must be finite and ordered")
        if not self.bounds[0] <= 0 <= self.bounds[1]:
            raise ValueError("nested zero-padded fits require bounds containing zero")
        if not isfinite(self.ridge) or self.ridge < 0:
            raise ValueError("ridge must be finite and nonnegative")
        if self.compute_dtype not in (torch.float32, torch.float64):
            raise ValueError("target subtraction requires float32 or float64")
        if self.gram_dtype not in (torch.float32, torch.float64):
            raise ValueError("Gram computation requires float32 or float64")

    @torch.no_grad()
    def build_system(
        self, prediction: Prediction, observation: AnchorObservation, readout: Readout
    ) -> FitSystem:
        full, base = observation.full_hidden, prediction.hidden_base
        _finite_tensor(full, shape=base.shape, device=base.device)
        _finite_tensor(base, shape=full.shape, device=full.device)
        for direction in prediction.directions:
            _finite_tensor(direction, shape=full.shape, device=full.device)
        count = len(prediction.directions)
        if count == 0:
            return FitSystem(
                torch.zeros(0, 0, dtype=torch.float64),
                torch.zeros(0, dtype=torch.float64),
            )
        displacement = full.to(self.compute_dtype) - base.to(self.compute_dtype)
        target = readout.jvp_at(full, displacement)
        if not target.is_floating_point() or not bool(torch.isfinite(target).all()):
            raise ValueError("readout target JVP must be finite and floating")
        columns = tuple(
            readout.jvp_at(full, d.to(self.compute_dtype))
            for d in prediction.directions
        )
        for column in columns:
            _finite_tensor(column, shape=target.shape, device=target.device)
        if self.gram_dtype == torch.float32:
            # This profile uses a small sampled readout and a packed FP32 Gram.
            matrix = torch.stack([column.float().flatten() for column in columns])
            gram = matrix @ matrix.T
            rhs = matrix @ target.float().flatten()
            system = torch.cat((gram, rhs[:, None]), dim=1).double().cpu()
            gram = system[:, :-1]
            return FitSystem((gram + gram.T) * 0.5, system[:, -1].contiguous())

        # Pack scalar reductions for one host transfer; never stack full output columns.
        packed = [torch.sum(column.double() * target.double()) for column in columns]
        packed.extend(
            torch.sum(columns[i].double() * columns[j].double())
            for i in range(count)
            for j in range(i, count)
        )
        scalars = torch.stack(packed).cpu()
        gram = torch.zeros(count, count, dtype=torch.float64)
        offset = count
        for i in range(count):
            for j in range(i, count):
                gram[i, j] = gram[j, i] = scalars[offset]
                offset += 1
        return FitSystem(gram, scalars[:count].clone())

    @torch.no_grad()
    def solve_prefixes(self, system: FitSystem) -> PrefixFits:
        count = system.rhs.numel()
        if system.rhs.ndim != 1 or system.gram.shape != (count, count):
            raise ValueError("invalid Gram/rhs shapes")
        values, diagnostics = [()], []
        # Empty fit still validates the quadratic through the same solver entry.
        if count == 0:
            self.solver.solve(system, bounds=self.bounds, ridge=self.ridge)
        for size in range(1, count + 1):
            prefix = FitSystem(system.gram[:size, :size], system.rhs[:size])
            result = self.solver.solve(prefix, bounds=self.bounds, ridge=self.ridge)
            if not result.converged:
                raise NumericalConvergenceError(
                    f"prefix {size} failed KKT tolerance: "
                    f"residual={result.relative_kkt_residual:.3g}"
                )
            values.append(result.coefficients)
            diagnostics.append(result)
        return PrefixFits(tuple(values), tuple(diagnostics))
