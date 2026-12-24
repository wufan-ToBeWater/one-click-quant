# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Hooks through which model policies customize the shared fused pipeline.

Checkpoint loading adapters can inherit this class to add fused-specific
behavior. Existing MoE-Quant adapters use its conservative defaults unchanged.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class FusedModelPolicy:
    """Default policy: no extra targets and no split across transform dependencies."""

    supports_fused_expert_chunks = False
    recipe_force_int8: tuple[str, ...] = ()
    additional_quantizable_leaves = frozenset()
    additional_quantizable_leaf_patterns = ()
    supported_recipe_options = frozenset({"flex_on_globals"})

    def configure_fused_recipe(
        self, recipe: dict[str, Any], *, bits: int, activation_bits: int,
        pack_format: str, weight_dtype: str,
    ) -> None:
        """Validate generic options; model subclasses interpret their own options."""
        options = recipe.get("fused") or {}
        if not isinstance(options, dict):
            raise TypeError("recipe.fused must be a mapping")
        unknown = set(options) - self.supported_recipe_options
        if unknown:
            raise ValueError(f"Model policy does not support fused options: {sorted(unknown)}")

    def manifest_metadata(self) -> dict[str, Any]:
        """Additional model-specific metadata for dry-run and output manifests."""
        return {}

    def split_preprocess_keys(
        self, keys: Sequence[str], recipe: dict[str, Any],
        transform_names: Sequence[str], *, preprocess_adapter_name: str,
    ) -> tuple[list[str], list[str]]:
        """Return (dependent keys, safe passthrough keys); default keeps all together."""
        return list(keys), []


def get_fused_policy(checkpoint_adapter: Any) -> FusedModelPolicy:
    """Reuse a local policy or supply safe defaults for existing loading adapters."""
    if isinstance(checkpoint_adapter, FusedModelPolicy):
        return checkpoint_adapter
    return FusedModelPolicy()
