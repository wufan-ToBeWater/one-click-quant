# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Resolve compatibility defaults without mutating a shared recipe."""


def transform_config(recipe, name):
    cfg = recipe.get(name) or {}
    mode = recipe.get("compatibility", "native")
    if mode == "native":
        return cfg
    if mode != "modelslim":
        raise ValueError("compatibility must be native or modelslim")
    if name == "quarot":
        return {"block_size": -1, "rotate_ov": True, **cfg, "modelslim": True}
    if name not in ("flex_awq_ssz", "flex_smooth_quant"):
        return cfg
    result = {
        "enable_subgraph_type": ["norm-linear", "linear-linear", "ov", "up-down"],
        **cfg,
        "modelslim": True,
        "search_step": 0.05,
        "max_search_consumers": 0,
        "max_search_tokens": 0,
        "group_method": cfg.get("group_method", "mean"),
        "fallback_if_worse": False,
        "search_statistic": "abs_max",
        "scale_statistic": "abs_max",
        "use_calib_acts": True,
        "search_use_plan": False,
        "search_weight_bits": 8,
    }
    if name == "flex_awq_ssz":
        if "qconfig" not in cfg:
            raise ValueError("ModelSlim flex_awq_ssz requires qconfig")
        result.update(scale_statistic="abs_mean", beta=0, group_method="max")
    elif cfg.get("alpha") is None or cfg.get("beta") is None:
        result.update(alpha=None, beta=None)
    return result
