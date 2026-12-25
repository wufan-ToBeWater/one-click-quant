# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check the Qwen4 W4A8 three-way experiment, without loading a full model.

Compare *all* non-W4 tensors, then measure per-projection weight MSE on a
fixed expert sample. This diagnostic does not estimate downstream accuracy.
"""

import argparse
import json
from collections import Counter
from pathlib import Path

import torch
from safetensors import safe_open

METHODS = ("rtn", "ssz", "clipped_rtn")


class Weights:
    def __init__(self, path):
        self.path = path
        self.files = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]

    def get(self, key, experts=None):
        with safe_open(self.path / self.files[key], framework="pt") as shard:
            if experts is None:
                return shard.get_tensor(key)
            data = shard.get_slice(key)
            return torch.stack([data[i] for i in experts])


def check_layout(models, modules):
    """Require the same 40x2 W4 targets, W8 methods, and all floating tensors."""
    first = models["rtn"]
    cfg = (first.path / "config.json").read_text()
    for method, model in models.items():
        manifest = json.loads((model.path / "fused_rtn_manifest.json").read_text())
        if manifest["transforms"] or manifest["round_scale_bf16"]:
            raise ValueError(f"{method}: expected no transforms and unrounded FP32 scales")
        if manifest["layer_bits"] != {"4": 80, "8": 351} or len(model.files) != 1897:
            raise ValueError(f"{method}: unexpected Qwen4 scope")
        if model.files.keys() != first.files.keys() or json.loads(
            (model.path / "config.json").read_text()
        ) != json.loads(cfg):
            raise ValueError(f"{method}: config or index differs from Direct")
        scales = {k.removesuffix(".weight_scale") for k in model.files if k.endswith(".weight_scale")}
        if len(scales) != 431 or not modules <= scales:
            raise ValueError(f"{method}: missing planned modules")
        if manifest["weight_methods"] != {k: method if k in modules else "rtn" for k in scales}:
            raise ValueError(f"{method}: wrong weight methods")
    variable = modules | {k + ".weight_scale" for k in modules}
    fixed = sorted(first.files.keys() - variable, key=lambda k: (first.files[k], k))
    for key in fixed:
        reference = first.get(key)
        for method in METHODS[1:]:
            value = models[method].get(key)
            if value.dtype != reference.dtype or not torch.equal(value, reference):
                raise ValueError(f"Unexpected difference in {method}: {key}")
            del value
        del reference
    return len(fixed)


def unpack_w4(model, key, experts, shape):
    codes = model.get(key, experts)
    scale = model.get(key + ".weight_scale", experts)
    if codes.dtype != torch.int8 or codes.shape != (*shape[:-1], shape[-1] // 2):
        raise ValueError(f"unexpected W4 storage at {key}")
    if scale.shape != (*shape[:-1], 1) or not torch.isfinite(scale).all() or not (scale > 0).all():
        raise ValueError(f"invalid scales at {key}")
    signed = torch.stack((codes >> 4, (codes << 4) >> 4), dim=-1).flatten(-2)
    return signed.float() * (scale.float() * 16)


def compare(source, models, layers, experts):
    def names(layer):
        prefix = f"model.language_model.layers.{layer}.mlp.experts."
        return [prefix + projection for projection in ("gate_up_proj", "down_proj")]

    fixed = check_layout(models, {key for i in range(40) for key in names(i)})
    counts = Counter()
    errors = {method: Counter() for method in METHODS}
    for i in layers:
        for key, parts in zip(names(i), (("gate", "up"), ("down",)), strict=True):
            weights = source.get(key, experts).float()
            for part, chunk in zip(parts, weights.chunk(len(parts), dim=1), strict=True):
                counts[part] += chunk.numel()
            for method, model in models.items():
                err = (unpack_w4(model, key, experts, weights.shape) - weights).square_()
                for part, chunk in zip(parts, err.chunk(len(parts), dim=1), strict=True):
                    errors[method][part] += chunk.sum(dtype=torch.float64).item()
    mse = {m: {p: errors[m][p] / n for p, n in counts.items()} for m in METHODS}
    return {
        "layers": layers,
        "experts": experts,
        "identical_non_w4_tensors": fixed,
        "sampled_values": counts,
        "mse": mse,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    for method in METHODS:
        parser.add_argument("--" + method.replace("_", "-"), type=Path, required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 9, 19, 29, 39])
    parser.add_argument("--experts", nargs="+", type=int, default=[0, 85, 170, 255])
    args = parser.parse_args()
    models = {m: Weights(getattr(args, m)) for m in METHODS}
    result = compare(Weights(args.source), models, args.layers, args.experts)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
