# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""QuaRot preprocess: fuse LN into Linear, then absorb Hadamard rotations into weights."""

from __future__ import annotations

from pathlib import Path

import torch
from loguru import logger
from safetensors.torch import save_file

from preprocess.io import WeightStore
from preprocess.transforms.base import (
    PreprocessContext,
    PreprocessTransform,
    module_layer_id,
)
from preprocess.transforms.compatibility import transform_config
from preprocess.transforms.hadamard import (
    QuaRotMode,
    create_rot,
    fuse_gemma_norm_into_linear,
    fuse_ln_into_linear,
    rotate_weight,
)


class QuaRotTransform(PreprocessTransform):
    name = "quarot"

    def apply(self, weights: WeightStore, ctx: PreprocessContext) -> None:
        adapter = ctx.require_adapter()
        cfg = ctx.text_config
        recipe = transform_config(ctx.recipe, self.name)
        if recipe.get("online") and ctx.extras.get("finalize_online_quarot"):
            from preprocess.online.quarot import validate_online_quarot

            validate_online_quarot(adapter, cfg, recipe)
            if recipe.get("max_layers") is not None or recipe.get("max_experts") is not None:
                raise ValueError("online QuaRot needs a complete global rotation")
            # Apply online input rotations after all offline scales, which do
            # not generally commute with the Kronecker factors.
            recipe = dict(recipe, online=False, down_proj_online_layers=[])
        fuse_ln = bool(recipe.get("fuse_ln", True))
        max_layers = recipe.get("max_layers")  # optional smoke limit
        max_experts = recipe.get("max_experts")
        if recipe.get("online") or recipe.get("down_proj_online_layers"):
            raise ValueError("online rotation requires online: true and a runtime-aware runner")
        if recipe.get("local_only", False):
            self.apply_local_pairs(weights, ctx)
            return

        num_layers = int(cfg["num_hidden_layers"])
        if max_layers is not None:
            num_layers = min(num_layers, int(max_layers))
        num_experts = int(cfg.get("num_experts") or 0)
        if max_experts is not None:
            num_experts = min(num_experts, int(max_experts))

        compute_device = (
            ctx.device
            if isinstance(ctx.device, torch.device) and ctx.device.type == "cuda"
            else torch.device("cpu")
        )
        pairs, meta, rots = self.rotation_plan(adapter, cfg, recipe, num_layers, num_experts)
        if ctx.extras.get("capture_rotation"):
            required = {name for pair in pairs for mapping in pair for name in mapping}
            missing = sorted(name for name in required if weights.weight_key(name) is None)
            if missing or "rot" not in rots:
                raise ValueError(f"incomplete global rotation, missing projections {missing}")
            ctx.extras["global_rotation"] = rots["rot"].to(compute_device)
        self.validate_ov(weights, ctx, meta)
        if fuse_ln:
            self._fuse_layernorms(weights, adapter, cfg, num_layers, ctx)

        # Pin rotation matrices on the compute device once (DeepSeek: ~7168² fp32).
        rots_compute = {k: v.to(compute_device) for k, v in rots.items()}
        logger.info(
            "QuaRot rotate compute_device={} rank={}/{}",
            compute_device,
            ctx.rank,
            ctx.world_size,
        )

        applied = 0
        skipped = 0
        for left_map, right_map in pairs:
            for mod, rot_key in right_map.items():
                if not ctx.owns_module(mod):
                    continue
                n = self._apply_one(
                    weights,
                    mod,
                    rots_compute[rot_key],
                    right=True,
                    device=compute_device,
                    block_size=self._block_size(meta, rot_key),
                )
                applied += int(n)
                skipped += int(not n)
                if applied and applied % 500 == 0:
                    logger.info("QuaRot rotate progress applied={} rank={}", applied, ctx.rank)
                    weights.maybe_spill()
                    if compute_device.type == "cuda":
                        torch.cuda.empty_cache()
            for mod, rot_key in left_map.items():
                if not ctx.owns_module(mod):
                    continue
                n = self._apply_one(
                    weights,
                    mod,
                    rots_compute[rot_key],
                    right=False,
                    device=compute_device,
                    block_size=self._block_size(meta, rot_key),
                )
                applied += int(n)
                skipped += int(not n)
                if applied and applied % 500 == 0:
                    logger.info("QuaRot rotate progress applied={} rank={}", applied, ctx.rank)
                    weights.maybe_spill()
                    if compute_device.type == "cuda":
                        torch.cuda.empty_cache()

        if ctx.extras.get("save_dir") and ctx.rank == 0:
            self.export_rotation(ctx.extras["save_dir"], recipe, rots)

        if compute_device.type == "cuda":
            del rots_compute
            torch.cuda.empty_cache()

        logger.info(
            "QuaRot done: rank={}/{} applied={} skipped_missing={} device={}",
            ctx.rank,
            ctx.world_size,
            applied,
            skipped,
            compute_device,
        )

    @staticmethod
    def validate_ov(weights, ctx, meta, layer=None):
        """Reject a partial or mis-sized V/O pair before rotating either side."""
        for pair in meta.get("ov_pairs", ()):
            src, dst = pair["source"], pair["target"]
            if layer is not None and module_layer_id(src) != layer:
                continue
            if not ctx.owns_module(src) and not ctx.owns_module(dst):
                continue
            a, b = weights.weight_key(src), weights.weight_key(dst)
            if a is None or b is None or not ctx.owns_module(src) or not ctx.owns_module(dst):
                raise ValueError(f"QuaRot requires both MLA projections: {src}, {dst}")
            kv, out = weights.get(a), weights.get(b)
            heads, k, v = pair["heads"], pair["key_dim"], pair["value_dim"]
            if (
                kv.ndim != 2
                or out.ndim != 2
                or kv.shape[0] != pair.get("source_heads", heads) * (k + v)
                or out.shape[1] != heads * v
            ):
                raise ValueError(f"invalid QuaRot MLA head layout: {src}, {dst}")

    @staticmethod
    def export_rotation(save_dir, recipe, rots):
        if recipe.get("export_extra_info", True) and "rot" in rots:
            optional = Path(save_dir) / "optional"
            optional.mkdir(parents=True, exist_ok=True)
            save_file({"global_rotation": rots["rot"].cpu()}, str(optional / "quarot.safetensors"))

    def rotation_plan(self, adapter, cfg, recipe, num_layers, num_experts):
        """Build identical offline rotations for full-model and streamed execution."""
        if recipe.get("online") or recipe.get("down_proj_online_layers"):
            raise ValueError("Online QuaRot requires a runtime rotation hook and cannot be folded offline")
        block_size = int(recipe.get("block_size", 32))
        seed = int(recipe.get("seed", 1234))
        pairs, meta = adapter.build_rotate_pairs(
            cfg, block_size=block_size, num_layers=num_layers, num_experts=num_experts or None
        )
        for spec in meta.values():
            if isinstance(spec, dict) and spec.get("mode") == "block_hadamard_shifted":
                spec["rot_step"] = recipe.get("rot_step", 1)
                spec["shift"] = recipe.get("shift", 16)
        modelslim = recipe.get("modelslim", False)
        rots = self._build_rot_tensors(meta, seed=seed, cfg=cfg, modelslim=modelslim)
        if recipe.get("rotate_ov"):
            # A single per-head [I_key, R_value] block is repeated across
            # kv_b_proj rows. Attention weights commute with the V rotation.
            ov = adapter.build_ov_pairs(cfg)
            if not ov:
                raise ValueError("rotate_ov requires adapter-declared value/output pairs")
            meta["ov_pairs"] = ov
            left, right = {}, {}
            for pair in ov:
                k, v = int(pair["key_dim"]), int(pair["value_dim"])
                vk, kvk = f"rot_v_{v}", f"rot_kv_head_{k}_{v}"
                if vk not in rots:
                    rots[vk] = create_rot(
                        QuaRotMode.HADAMARD, v, block_size=block_size, seed=seed, modelslim=modelslim
                    )
                if kvk not in rots:
                    rots[kvk] = torch.block_diag(torch.eye(k), rots[vk])
                left[pair["source"]] = kvk
                right[pair["target"]] = vk
            pairs = [*pairs, (left, right)]
        return pairs, meta, rots

    def _build_rot_tensors(
        self, meta: dict, seed: int, cfg: dict, modelslim=False
    ) -> dict[str, torch.Tensor]:
        mode_map = {
            "hadamard": QuaRotMode.HADAMARD,
            "block_hadamard_shifted": QuaRotMode.BLOCK_HADAMARD_SHIFTED,
            "orthogonal": QuaRotMode.ORTHOGONAL,
        }
        rots: dict[str, torch.Tensor] = {}
        for key, spec in meta.items():
            if key == "qk_rope":
                continue
            if not isinstance(spec, dict) or "size" not in spec:
                continue
            size = int(spec["size"])
            if size <= 0:
                continue
            mode = mode_map[spec.get("mode", "hadamard")]
            rots[key] = create_rot(
                mode,
                size=size,
                block_size=int(spec.get("block_size", -1)),
                seed=seed,
                rot_step=spec.get("rot_step", 1),
                modelslim=modelslim,
                shift=spec.get("shift", 16),
                dtype=torch.float32,
            )

        # kv_a stacked rotation: block_diag(rot_kv, I_rope)
        qk_rope = int(meta.get("qk_rope") or cfg.get("qk_rope_head_dim") or 0)
        if "rot_kv" in rots and qk_rope > 0:
            eye = torch.eye(qk_rope, dtype=torch.float32)
            rots["rot_kv_block"] = torch.block_diag(rots["rot_kv"], eye)
        elif "rot_kv" in rots:
            rots["rot_kv_block"] = rots["rot_kv"]
        return rots

    @staticmethod
    def _block_size(meta, key):
        spec = meta.get(key, {})
        return spec.get("block_size") if isinstance(spec, dict) and spec.get("mode") == "hadamard" else None

    def apply_local_pairs(self, weights, ctx):
        """Offline rotations only between adapter-proven consecutive linears."""
        cfg = transform_config(ctx.recipe, self.name)
        pairs = ctx.require_adapter().build_linear_pairs(ctx.text_config)
        if not pairs:
            raise ValueError("local QuaRot requires adapter-proven consecutive linear pairs")
        count = 0
        for src, dst in pairs:
            if not ctx.owns_module(src):
                continue
            sk, dk = weights.weight_key(src), weights.weight_key(dst)
            if sk is None and dk is None:
                continue
            if sk is None or dk is None:
                raise ValueError(f"local QuaRot missing pair: {src} -> {dst}")
            a, b = weights.get(sk), weights.get(dk)
            if (
                a.dim() != 2
                or b.dim() != 2
                or a.shape[0] != b.shape[1]
                or not a.is_floating_point()
                or not b.is_floating_point()
            ):
                raise ValueError(f"local QuaRot incompatible pair: {src} -> {dst}")
            block_size = int(cfg.get("block_size", 32))
            rot = create_rot(
                QuaRotMode.HADAMARD,
                a.shape[0],
                block_size=block_size,
                seed=int(cfg.get("seed", 1234)),
                modelslim=cfg.get("modelslim", False),
            )
            self._apply_one(weights, src, rot, right=False, device=ctx.device, block_size=block_size)
            self._apply_one(weights, dst, rot, right=True, device=ctx.device, block_size=block_size)
            count += 2
        return count

    def _apply_one(
        self,
        weights: WeightStore,
        module: str,
        rot: torch.Tensor,
        right: bool,
        device: torch.device | None = None,
        block_size: int | None = None,
    ) -> bool:
        key = weights.weight_key(module)
        if key is None:
            return False
        w = weights.get(key, device=device if device is not None else "cpu")
        if w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
            raise TypeError(
                f"QuaRot: expected float weight for {key}, got {w.dtype}. "
                "Dequantize MXFP4/INT packs before preprocess."
            )
        new_w = rotate_weight(w, rot, right_rotate=right, device=device, block_size=block_size)
        bias_key = f"{module}.bias"
        if not right and weights.has(bias_key):
            bias = weights.get(bias_key)
            if not bias.is_floating_point() or bias.shape != w.shape[:-1]:
                raise ValueError(f"QuaRot: incompatible bias {bias_key} for {key}")
            # Treat the bias as one extra column, including stacked experts.
            rotated = rotate_weight(
                bias.unsqueeze(-1), rot, right_rotate=False, device=device, block_size=block_size
            )
            weights.set(bias_key, rotated.squeeze(-1).detach())
        weights.set(key, new_w.detach())
        return True

    def _fuse_layernorms(
        self,
        weights: WeightStore,
        adapter,
        cfg: dict,
        num_layers: int,
        ctx: PreprocessContext,
        ln_map=None,
    ) -> None:
        if ln_map is None:
            ln_map = adapter.build_ln_fuse_map(cfg, num_layers)
        gemma = adapter.norm_affine() == "gemma"
        fuse_fn = fuse_gemma_norm_into_linear if gemma else fuse_ln_into_linear
        compute_device = (
            ctx.device
            if isinstance(ctx.device, torch.device) and ctx.device.type == "cuda"
            else torch.device("cpu")
        )
        logger.info(
            "QuaRot LN-fuse compute_device={} rank={}/{}",
            compute_device,
            ctx.rank,
            ctx.world_size,
        )
        fused = 0
        for ln_mod, linears in ln_map.items():
            if not ctx.owns_module(ln_mod):
                continue
            ln_key = weights.weight_key(ln_mod)
            if ln_key is None:
                continue
            ln_w = weights.get(ln_key, device=compute_device)
            if ln_w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                raise TypeError(f"QuaRot LN-fuse: expected float norm {ln_key}, got {ln_w.dtype}")
            fused_here = 0
            # Check every local consumer before changing any weight or gamma.
            local_linears = [lin for lin in linears if ctx.owns_module(lin)]
            for lin in local_linears:
                lin_key = weights.weight_key(lin)
                if lin_key is None:
                    raise ValueError(f"QuaRot: {ln_mod} missing required consumer {lin}")
                w = weights.get(lin_key)
                if w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise TypeError(f"QuaRot: nonfloating consumer {lin}")
                if ln_w.dim() != 1 or w.shape[-1] != ln_w.numel():
                    raise ValueError(f"QuaRot: incompatible norm-consumer pair {ln_mod} -> {lin}")
            for lin in local_linears:
                lin_key = weights.weight_key(lin)
                if lin_key is None:
                    continue
                w = weights.get(lin_key, device=compute_device)
                if w.dtype not in (torch.float16, torch.bfloat16, torch.float32):
                    raise TypeError(f"QuaRot LN-fuse: expected float linear {lin_key}, got {w.dtype}")
                weights.set(lin_key, fuse_fn(ln_w, w))
                fused += 1
                fused_here += 1
                if compute_device.type == "cuda" and fused_here and fused_here % 64 == 0:
                    torch.cuda.empty_cache()
            # Only clear gamma when at least one Linear absorbed it.
            # RMSNorm identity is ones; Gemma identity is zeros (forward uses 1+gamma).
            if fused_here > 0:
                if gemma:
                    weights.set(ln_key, torch.zeros_like(ln_w))
                else:
                    weights.set(ln_key, torch.ones_like(ln_w))
            else:
                logger.warning(
                    "QuaRot LN-fuse: {} had 0 successful Linear absorbs; keeping original gamma",
                    ln_mod,
                )
            # DeepSeek: thousands of expert linears; spill early so dirty cache
            # cannot accumulate across the whole LN-fuse pass.
            if fused and fused % 200 == 0:
                n = weights.maybe_spill()
                if n:
                    logger.info(
                        "QuaRot LN-fuse mid-spill tensors={} fused={} rank={}",
                        n,
                        fused,
                        ctx.rank,
                    )
        logger.info("QuaRot LN-fuse absorbed into {} linears (rank={})", fused, ctx.rank)
