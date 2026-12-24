# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Streaming sums. Adapter owns gate shape and base-construction policy."""

import torch
from torch import Tensor


class ResidualAccumulator:
    def __init__(
        self,
        reference: Tensor,
        gate_rank: int,
        *,
        accumulate_residual: bool = True,
        residual_dtype: torch.dtype = torch.float32,
        native_banks: bool = False,
        bank_dtype: torch.dtype | None = None,
    ):
        if type(gate_rank) is not int or gate_rank < 0:
            raise ValueError("gate_rank must be a nonnegative integer")
        self._bank_dtype = bank_dtype
        storage_dtype = bank_dtype or (
            reference.dtype if native_banks else torch.float32
        )
        self._native_banks = storage_dtype != torch.float32
        self._shape, self._device = reference.shape, reference.device
        self.residual = (
            torch.zeros_like(reference, dtype=residual_dtype)
            if accumulate_residual
            else None
        )
        self.banks = tuple(
            torch.zeros_like(reference, dtype=storage_dtype) for _ in range(gate_rank)
        )

    @torch.no_grad()
    def add(self, feature: Tensor, gate: Tensor, weights: tuple[Tensor, ...]) -> None:
        if self.residual is None:
            raise ValueError(
                "initialize with accumulate_residual=True to add a gated residual"
            )
        self._add(feature, weights, gate)

    @torch.no_grad()
    def add_banks(self, feature: Tensor, weights: tuple[Tensor, ...]) -> None:
        """Accumulate directions when the caller measures the base residual."""
        self._add(feature, weights, None)

    def _add(
        self, feature: Tensor, weights: tuple[Tensor, ...], gate: Tensor | None
    ) -> None:
        if feature.shape != self._shape or len(weights) != len(self.banks):
            raise ValueError("feature shape or component count mismatch")
        factors = weights if gate is None else (gate, *weights)
        if any(t.device != self._device for t in (feature, *factors)):
            raise ValueError("all tensors must share the accumulator device")
        for coefficient in factors:
            try:
                shape = torch.broadcast_shapes(coefficient.shape, feature.shape)
            except RuntimeError as error:
                raise ValueError(
                    "gate/weights cannot broadcast to feature shape"
                ) from error
            if shape != feature.shape:
                raise ValueError("gate/weights must broadcast to feature shape")
        if gate is not None and self.residual is not None:
            self.residual.add_(
                gate.to(self.residual.dtype) * feature.to(self.residual.dtype)
            )
        value = feature
        if weights:
            if self._bank_dtype is not None:
                value = feature.to(self._bank_dtype)
            elif not self._native_banks:
                value = feature.float()
        for bank, weight in zip(self.banks, weights, strict=True):
            if self._native_banks:
                bank.add_(value * weight.to(value.dtype))
            else:
                bank.addcmul_(weight.float(), value)
