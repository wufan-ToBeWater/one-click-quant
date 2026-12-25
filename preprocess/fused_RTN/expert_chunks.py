# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Stream raw fused gate/up and down tensors along the expert axis.

Each AWQ dependency stays within one chunk. SlimQuant still needs a single
tensor per projection, so allocate the final packed codes and scales on host.
"""

import logging
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from .layer_flex import apply_layer_flex
from .rtn import chunk_rows_for
from .stores import DeviceWeightStore

logger = logging.getLogger(__name__)


def pair(prefix):
    return tuple(prefix.rstrip(".") + ".mlp.experts." + name for name in ("gate_up_proj", "down_proj"))


def validate(ns, recipe, transforms, naming, specs):
    count = getattr(ns, "expert_chunk_size", 0)
    if not count:
        return
    if count < 0 or getattr(ns, "calib_data", None) or getattr(ns, "ep_layout", None) == "expert":
        raise ValueError("expert chunks require positive size and layer ownership without --calib-data")
    if recipe.get("adapter") != "qwen3_8_flash_next":
        raise ValueError("expert chunks require bare fused Qwen gate_up_proj and down_proj tensors")
    for stage in transforms:
        if stage == "flex_awq_ssz" and recipe.get(stage, {}).get("enable_subgraph_type", ["up-down"]) == [
            "up-down"
        ]:
            continue
        if stage in ("flex_smooth_quant", "flex_smooth"):
            include = recipe.get("flex_smooth_quant", {}).get("include") or []
            if include and all(item.startswith("mtp.") for item in include):
                continue
        raise ValueError("expert chunks support Direct, up-down AWQ and MTP-only SmoothQuant")
    for prefix in naming.prefixes:
        for key in pair(prefix):
            spec = specs.get(key)
            if spec is None or spec.weight_dtype != "int8":
                raise ValueError(f"expert chunks need both routed projections on integer quantization: {key}")


@torch.no_grad()
def pack_pair(loader, prefix, ctx, specs, plan, writer, chunk_size, budget, transforms):
    keys = pair(prefix)
    buffers = {}
    with ExitStack() as stack:
        slices = {}
        for key in keys:
            file = Path(loader.model_dir) / loader.weight_map[key]
            handle = stack.enter_context(safe_open(file, framework="pt"))
            slices[key] = handle.get_slice(key)
            if slices[key].get_dtype() not in ("BF16", "F16", "F32"):
                raise ValueError(f"unsupported raw expert dtype for {key}")
        count, width, hidden = slices[keys[0]].get_shape()
        if not count or width % 2 or slices[keys[1]].get_shape() != [count, hidden, width // 2]:
            raise ValueError(f"incompatible fused expert shapes at {prefix}")
        size = (width + width // 2) * hidden * torch.empty((), dtype=loader.dtype).element_size()
        if budget:
            if budget < size:
                raise ValueError(f"one expert needs {size} bytes at {prefix}")
            chunk_size = min(chunk_size, budget // size)
        logger.info("streaming %s routed experts in chunks of %s for %s", count, chunk_size, prefix)
        for begin in range(0, count, chunk_size):
            end = min(count, begin + chunk_size)
            store = DeviceWeightStore(
                {k: s[begin:end].to(device=ctx.device, dtype=loader.dtype) for k, s in slices.items()},
                ctx.device,
            )
            ctx.extras.update(expert_offset=begin, total_experts=count, applied_transforms=[])
            if transforms:
                apply_layer_flex(store, ctx, ctx.recipe, transform_names=list(transforms))
            for key in keys:
                weight = store.pop(key)
                spec = specs[key]
                packed = spec.pack(
                    weight, chunk_rows=chunk_rows_for(weight.size(-1), method=spec.weight_method)
                )
                for suffix, output in (("weight", key), ("weight_scale", plan.scale_key(key))):
                    if output not in buffers:
                        value = packed[suffix]
                        buffers[output] = torch.empty(
                            (count, *value.shape[1:]), dtype=value.dtype, device="cpu"
                        )
                        del value
                    buffers[output][begin:end].copy_(packed[suffix])
                del weight, packed
            del store
    writer.add(buffers, bits_by_module={key: specs[key].bits for key in keys})
