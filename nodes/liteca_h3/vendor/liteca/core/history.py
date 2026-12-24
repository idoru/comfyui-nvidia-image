# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Bounded node container with explicit revision-checked commits."""

from liteca.core.types import CacheNode, HistoryView
from liteca.errors import StaleUpdateError


class History:
    def __init__(self, capacity: int):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("capacity must be a positive integer")
        self._capacity = capacity
        self._nodes: tuple[CacheNode, ...] = ()
        self._version = 0

    def snapshot(self) -> HistoryView:
        return HistoryView(self._version, self._nodes)

    def commit(self, node: CacheNode, *, expected_version: int) -> None:
        if expected_version != self._version:
            raise StaleUpdateError("history changed after preparation")
        if self._nodes and node.step <= self._nodes[-1].step:
            raise ValueError("anchor steps must increase")
        self._nodes = (*self._nodes, node)[-self._capacity :]
        self._version += 1

    def reset(self) -> None:
        self._nodes = ()
        self._version += 1
