# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""Shared capability and state errors."""


class IntegrationNotImplementedError(NotImplementedError):
    """No validated model integration is available."""


class StaleUpdateError(RuntimeError):
    """An update belongs to old or different runtime state."""


class NumericalConvergenceError(RuntimeError):
    """A bounded fit did not meet its KKT tolerance and cannot be deployed."""
