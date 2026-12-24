# SPDX-FileCopyrightText: 2026 Mian-Heng Shan
# SPDX-License-Identifier: Apache-2.0
#
# Original method: LiteCa: Memory-Efficient Feature Caching for Diffusion Acceleration
# Repository: https://github.com/samynhn/LiteCa

"""LiteCa settings and model YAML loading."""

from liteca.config.loader import load_model_config, load_preset
from liteca.config.schema import AutoRankMode, LiteCaConfig, RankPolicyName

__all__ = [
    "AutoRankMode",
    "LiteCaConfig",
    "RankPolicyName",
    "load_model_config",
    "load_preset",
]
