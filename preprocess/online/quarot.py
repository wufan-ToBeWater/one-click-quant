# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Runtime QuaRot for row-parallel O and down projections.

A projection W consumes xR with stored weight WR. R = A ⊗ B is applied
without ever allocating a hidden_size² matrix. A is block diagonal.
"""

import json
from pathlib import Path

import torch
import torch.distributed as dist
from safetensors import safe_open
from safetensors.torch import save_file

from preprocess.transforms.base import module_layer_id
from preprocess.transforms.compatibility import transform_config
from preprocess.transforms.hadamard import QuaRotMode, create_rot

FILE = "optional/quarot_online.safetensors"


def _power_of_two(n):
    return type(n) is int and n > 0 and (n & (n - 1)) == 0


def _dimensions(width, block):
    # Choose a near-square rectangular decomposition with aligned blocks.
    candidates = [
        (width // b, b) for b in range(1, min(width, 256) + 1) if width % b == 0 and (width // b) % block == 0
    ]
    if not candidates:
        raise ValueError("max_tp_size must divide down_proj input width")
    supported = [
        pair for pair in candidates if pair[0] <= pair[1] and all(d in (1, 2) or d % 4 == 0 for d in pair)
    ]
    return min(supported or candidates, key=lambda ab: (abs(ab[0] - ab[1]), ab[0]))


def rotate_input(x, a, b):
    """Right multiplication by repeated A ⊗ B. B=None denotes identity for O."""
    if x.shape[-1] % len(a) or (b is not None and x.shape[-1] % (len(a) * len(b))):
        raise ValueError("online rotation input width is not aligned")
    dtype = x.dtype
    dim = len(b) if b is not None else x.shape[-1] // len(a)
    view = x.float().reshape(*x.shape[:-1], x.shape[-1] // (len(a) * dim), len(a), dim)
    if b is not None:
        view = view @ b
    return (a.T @ view).reshape_as(x).to(dtype)


class _Rotate:
    def __init__(self, a, b, width, tile_width, group):
        self.a, self.b = a, b
        self.width, self.tile_width, self.group = width, tile_width, group

    def __call__(self, module, args):
        x = args[0]
        shard_width = x.shape[-1]
        world = 1 if self.group is None else dist.get_world_size(self.group)
        if shard_width * world != self.width:
            raise ValueError("online rotation expects contiguous equal-width input shards")
        gather = shard_width % self.tile_width != 0
        if gather:
            parts = [torch.empty_like(x) for _ in range(world)]
            dist.all_gather(parts, x.contiguous(), group=self.group)
            x = torch.cat(parts, dim=-1)
        tiles = x.reshape(*x.shape[:-1], x.shape[-1] // self.tile_width, self.tile_width)
        output = rotate_input(
            tiles, self.a.to(x.device), None if self.b is None else self.b.to(x.device)
        ).reshape_as(x)
        if gather:
            output = output.chunk(world, dim=-1)[dist.get_rank(self.group)].contiguous()
        return (output, *args[1:])


def _install(model, plan, tensors, tp_group):
    world = 1 if tp_group is None else dist.get_world_size(tp_group)
    block = plan["max_tp_size"]
    if not _power_of_two(world) or not _power_of_two(block) or world > block:
        raise ValueError("TP size must be a power of two <= max_tp_size")
    hooks = []
    for name, (width, tile_width, factor) in plan["targets"].items():
        mod = model.get_submodule(name)
        if any(isinstance(hook, _Rotate) for hook in mod._forward_pre_hooks.values()):
            raise ValueError(f"online rotation already installed for {name}")
        if getattr(mod, "in_features", None) != width // world or width % world:
            raise ValueError(f"{name}: row-parallel width does not match TP group")
        a = tensors["block"]
        b = tensors[factor] if factor else None
        if (
            a.shape != (block, block)
            or tile_width % block
            or width % tile_width
            or (b is not None and b.shape != (tile_width // block, tile_width // block))
        ):
            raise ValueError(f"{name}: invalid rotation metadata")
        # O uses identity within each head. Reshape to independent head blocks
        # so a TP shard can contain any whole number of blocks.
        hooks.append(
            (
                mod,
                _Rotate(
                    a.to(mod.weight.device),
                    None if b is None else b.to(mod.weight.device),
                    width,
                    tile_width,
                    tp_group,
                ),
            )
        )
    return [mod.register_forward_pre_hook(hook, prepend=True) for mod, hook in hooks]


def move_online_quarot(source, replacement):
    """Move only QuaRot pre-hooks when a quantizer replaces a Linear module."""
    for key, hook in list(source._forward_pre_hooks.items()):
        if isinstance(hook, _Rotate):
            replacement.register_forward_pre_hook(hook, prepend=True)
            del source._forward_pre_hooks[key]


def attach_online_quarot(model, directory, *, tp_group=None):
    """Attach compensating pre-hooks once to an already transformed checkpoint."""
    with safe_open(Path(directory) / FILE, framework="pt", device="cpu") as data:
        plan = json.loads(data.metadata()["plan"])
        names = data.keys()
        tensors = {key: data.get_tensor(key) for key in names}
    return _install(model, plan, tensors, tp_group)


def validate_online_quarot(adapter, cfg, q):
    """Check the requested topology before touching any projection weights."""
    block = q.get("max_tp_size", 4)
    if not _power_of_two(block):
        raise ValueError("max_tp_size must be a positive power of two")
    layers = q.get("down_proj_online_layers", [])
    if not isinstance(layers, list) or any(
        type(i) is not int or not 0 <= i < cfg["num_hidden_layers"] for i in layers
    ):
        raise ValueError("invalid down_proj_online_layers")
    pairs = adapter.build_ov_pairs(cfg)
    if not pairs or q.get("local_only"):
        raise ValueError("online rotation requires adapter-declared O projections and global QuaRot")
    if any(pair["heads"] % block for pair in pairs):
        raise ValueError("max_tp_size must divide attention head count")
    return block, layers, pairs


@torch.no_grad()
def finish_online_quarot(store, adapter, cfg, recipe, stages, *, model=None, directory=None):
    """Fold after all offline Flex compensation, before packing or evaluation."""
    if "quarot" not in stages:
        return
    q = transform_config(recipe, "quarot")
    if not q.get("online"):
        return
    block, layers, pairs = validate_online_quarot(adapter, cfg, q)
    seed = int(q.get("seed", 1234))
    tensors = {"block": create_rot(QuaRotMode.HADAMARD, block, seed=seed, modelslim=True)}
    targets = {}
    for pair in pairs:
        heads, dim = pair["heads"], pair["value_dim"]
        targets[pair["target"]] = (heads * dim, block * dim, None)
    seen = set()
    for key in store.names():
        if not key.endswith(".weight") or module_layer_id(key) not in layers:
            continue
        down = adapter.resolve_up_down(key.removesuffix(".weight"))
        if down is None:
            continue
        w = store.get(down + ".weight")
        if w.ndim != 2:
            raise ValueError("online down rotation needs separate Linear projections")
        width = w.shape[-1]
        _, b = _dimensions(width, block)
        factor = f"right_{b}"
        if factor not in tensors:
            tensors[factor] = create_rot(
                QuaRotMode.HADAMARD, b, seed=seed, modelslim=q.get("modelslim", False) or _power_of_two(b)
            )
        targets[down] = (width, block * b, factor)
        seen.add(module_layer_id(down))
    if seen != set(layers):
        raise ValueError("selected down_proj layer has no adapter-declared up/down pair")
    plan = {"targets": targets, "max_tp_size": block}
    for name, (width, _, _) in targets.items():
        w = store.get(name + ".weight")
        if w.ndim != 2 or w.shape[-1] != width or not w.is_floating_point():
            raise ValueError(f"{name}: invalid online QuaRot weight")
    for name, (width, tile_width, factor) in targets.items():
        w = store.get(name + ".weight")
        a = tensors["block"].to(w.device)
        b = tensors[factor].to(w.device) if factor else None
        tiles = w.view(w.size(0), width // tile_width, tile_width)
        store.set(name + ".weight", rotate_input(tiles, a, b).view_as(w))
        store.maybe_spill()
    if model is not None:
        _install(model, plan, tensors, None)
    if directory is not None:
        path = Path(directory) / FILE
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path), metadata={"plan": json.dumps(plan)})
    cfg["quarot_online"] = FILE


def detach_online_quarot(model):
    """Remove only our hooks, including hooks moved across temporary projections."""
    for module in model.modules():
        for key, hook in list(module._forward_pre_hooks.items()):
            if isinstance(hook, _Rotate):
                del module._forward_pre_hooks[key]
