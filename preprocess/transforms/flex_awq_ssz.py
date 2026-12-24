# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Activation-aware UpDown scaling evaluated with the deployable quantizer."""

from __future__ import annotations

import torch
from loguru import logger

from preprocess.calib import select_activations
from preprocess.fused_RTN.rtn import ssz_channelwise
from preprocess.quantization import QuantSpec, module_spec
from preprocess.transforms.absorb import (
    absorb_fused_gate_up_down,
    absorb_mla_ov,
    absorb_norm_linear,
    absorb_up_down,
    compute_weight_channel_max,
    require_float_weight,
    scale_last_dim,
)
from preprocess.transforms.base import PreprocessContext, PreprocessTransform
from preprocess.transforms.compatibility import transform_config
from preprocess.transforms.search import record_search, search_scales, shared_status
from preprocess.transforms.subgraph import Subgraph, resolve_subgraphs


@torch.no_grad()
def fake_quant_weight_ssz(weight, step=10, *, bits=4):
    """Compatibility entry for SSZ fake quantisation.

    ``step=1`` historically meant the old RTN compatibility path and remains
    available for older recipes.  New plans use ``QuantSpec(weight_method=
    'ssz')`` and therefore always run the iterative algorithm.
    """
    if step < 1:
        raise ValueError("ssz_step must be positive")
    if int(step) == 1:
        return QuantSpec(bits=bits).weight(weight)
    codes, scale = ssz_channelwise(weight, bits, step=int(step), round_scale_bf16=False)
    return codes.float() * scale


@torch.no_grad()
def search_alpha_awq_ssz(act, down_weight, search_step=0.1, ssz_step=10, weight_bits=4):
    if ssz_step < 1:
        raise ValueError("ssz_step must be positive")
    result = search_scales(
        act,
        [(down_weight, QuantSpec(bits=weight_bits, weight_method="ssz", ssz_step=int(ssz_step)))],
        search_step=search_step,
        awq=True,
        candidate_statistic="abs_max",
        result_statistic="abs_mean",
        max_tokens=0,
    )
    return result.alpha, result.error


def _intermediate_act_proxy(weight):
    return compute_weight_channel_max(weight, along="in").unsqueeze(0)


def _search_qconfig(qconfig, *, modelslim=False):
    """Translate the supported ModelSlim search quantizers, never the packing plan."""
    if not isinstance(qconfig, dict) or not isinstance(qconfig.get("weight"), dict):
        raise TypeError("flex_awq_ssz.qconfig requires a weight mapping")
    weight = qconfig["weight"]
    act = qconfig.get("act", {"dtype": "float"})
    if not isinstance(act, dict) or set(qconfig) - {"weight", "act"}:
        raise ValueError("AWQ qconfig expects act and weight mappings")
    bits = {"int4": 4, "int8": 8}.get(weight.get("dtype"))
    method = {"minmax": "rtn", "ssz": "ssz"}.get(weight.get("method"))
    ext = weight.get("ext") or {}
    if (
        bits is None
        or method is None
        or weight.get("symmetric", True) is not True
        or weight.get("scope") != "per_channel"
        or not isinstance(ext, dict)
        or set(ext) - ({"step"} if method == "ssz" else set())
    ):
        raise ValueError("AWQ qconfig requires symmetric per_channel int4/int8 minmax or ssz weights")
    quantize_activation = act.get("dtype") != "float"
    if (
        act.get("ext")
        or (
            quantize_activation
            and (
                act.get("dtype") != "int8"
                or act.get("scope") != "per_token"
                or act.get("symmetric", True) is not True
                or act.get("method") != "minmax"
            )
        )
        or (not quantize_activation and act.get("method", "none") != "none")
    ):
        raise ValueError("AWQ qconfig supports float or symmetric per_token int8 minmax activations")
    return QuantSpec(
        bits, weight_method=method, ssz_step=int(ext.get("step", 50 if modelslim else 10))
    ), quantize_activation


class FlexAwqSszTransform(PreprocessTransform):
    name = "flex_awq_ssz"

    def calibration_targets(self, weights, ctx):
        cfg = transform_config(ctx.recipe, self.name)
        kinds = cfg.get("enable_subgraph_type", ("up-down",))
        targets = set()
        for graph in resolve_subgraphs(weights, ctx, cfg, kinds=kinds):
            if graph.kind == "norm-linear":
                targets.update(
                    s for s in graph.targets if weights.weight_key(s) is not None and ctx.owns_module(s)
                )
            else:
                targets.add(graph.search_target)
        return sorted(targets)

    def apply(self, weights, ctx: PreprocessContext):
        cfg = transform_config(ctx.recipe, self.name)
        kinds = cfg.get("enable_subgraph_type", ("up-down",))
        if "qconfig" in cfg:
            _search_qconfig(cfg["qconfig"], modelslim=cfg.get("modelslim", False))
        graphs = resolve_subgraphs(weights, ctx, cfg, kinds=kinds)
        if ctx.extras.get("shared_ep") and "norm-linear" in (kinds or ()):
            groups = [graph.source for graph in graphs if graph.kind == "norm-linear"]
            if any(other != groups for other in shared_status(ctx, groups)):
                raise ValueError("shared AWQ Norm groups differ across EP ranks")
        if not graphs:
            logger.warning("flex_awq_ssz: no selected subgraphs")
            return
        for graph in graphs:
            if graph.kind == "up-down":
                self._apply_up_down(weights, ctx, cfg, graph)
            else:
                self._apply_graph(weights, ctx, cfg, graph)

    def _apply_up_down(self, weights, ctx, cfg, graph: Subgraph):
        up, down = graph.source, graph.search_target
        up_key, down_key = weights.weight_key(up), weights.weight_key(down)
        if up_key is None or down_key is None:
            raise ValueError(f"{up}: missing UpDown dependency {down}")
        wu = require_float_weight(weights, up_key, self.name)
        wd = require_float_weight(weights, down_key, self.name)
        if wu.dim() == wd.dim() == 3:
            if wu.shape[1] % 2 or wd.shape != (wu.shape[0], wu.shape[2], wu.shape[1] // 2):
                raise ValueError(f"{up}: incompatible fused gate/up/down layout")
            scales = []
            offset = ctx.extras.get("expert_offset", 0)
            total = ctx.extras.get("total_experts", len(wd))
            for expert in range(len(wd)):
                result = self._search(
                    ctx, cfg, down, wd[expert], expert=offset + expert, num_experts=total, subgraph=graph
                )
                scales.append(torch.ones(wd.shape[-1]) if result is None else result.scales.cpu())
            absorb_fused_gate_up_down(weights, up, down, torch.stack(scales))
            return
        if wu.dim() != 2 or wd.dim() != 2 or wu.shape[0] != wd.shape[-1]:
            raise ValueError(f"{up}: incompatible UpDown layout")
        result = self._search(ctx, cfg, down, wd, subgraph=graph)
        if result is not None:
            absorb_up_down(weights, up, down, result.scales)

    def _apply_graph(self, weights, ctx, cfg, graph: Subgraph):
        if graph.kind == "norm-linear":
            consumers = tuple(s for s in graph.targets if ctx.owns_module(s))
            missing = [s for s in (graph.source, *consumers) if weights.weight_key(s) is None]
            problems = shared_status(ctx, missing or (None if consumers else "empty local group"))
            if any(problems):
                raise ValueError(f"{graph.source}: missing required AWQ consumers {problems}")
            if ctx.require_adapter().hidden_smooth_partners(graph.source, ctx.text_config):
                raise ValueError(f"{graph.source}: AWQ cannot absorb a tied hyper-connection scale")
            target = consumers[0]
        else:
            target = graph.search_target
            consumers = (target,)
        key = weights.weight_key(target)
        if key is None:
            raise ValueError(f"{graph.kind}: missing target weight {target}")
        weight = require_float_weight(weights, key, self.name)
        result = self._search(
            ctx, cfg, target, weight, consumers=consumers, subgraph=graph, weights_store=weights
        )
        if result is None:
            return
        if graph.kind == "norm-linear":
            absorb_norm_linear(
                weights,
                graph.source,
                consumers,
                result.scales,
                norm_style=ctx.require_adapter().norm_affine(),
            )
        elif graph.kind == "linear-linear":
            absorb_up_down(weights, graph.source, target, result.scales)
        elif graph.kind == "ov":
            absorb_mla_ov(
                weights,
                graph.source,
                target,
                result.scales,
                source_heads=graph.metadata.get("source_heads"),
                heads=int(graph.metadata["heads"]),
                key_dim=int(graph.metadata["key_dim"]),
                value_dim=int(graph.metadata["value_dim"]),
            )
        elif graph.kind == "non-fusion":
            self._absorb_nonfusion(weights, ctx, graph, result.scales)

    def _absorb_nonfusion(self, weights, ctx, graph, scales):
        sink = ctx.extras.get("nonfusion_scale_sink")
        if sink is None:
            raise ValueError(
                "FlexAWQSSZ NonFusion requires ctx.extras['nonfusion_scale_sink']; "
                "a static checkpoint cannot absorb the inverse runtime input scale"
            )
        for target in graph.targets:
            key = weights.weight_key(target)
            if key is None:
                raise ValueError(f"NonFusion target missing: {target}")
            weights.set(key, scale_last_dim(require_float_weight(weights, key, self.name), scales))
        sink(graph, scales.detach().cpu())

    def _search(
        self,
        ctx,
        cfg,
        down,
        weight,
        *,
        expert=None,
        num_experts=None,
        consumers=None,
        subgraph=None,
        weights_store=None,
    ):
        kind = getattr(subgraph, "kind", "up-down")
        reference_awq = getattr(ctx.adapter, "awq_use_scale_statistic", False)
        custom_spec, quantize_activation = (
            _search_qconfig(cfg["qconfig"], modelslim=cfg.get("modelslim", False))
            if "qconfig" in cfg
            else (None, True)
        )
        default_statistic = "abs_mean" if reference_awq or custom_spec else "abs_max"
        final_statistic = cfg.get("scale_statistic", cfg.get("act_statistic", default_statistic))
        consumers = consumers or (down,)
        shared = kind == "norm-linear" and bool(ctx.extras.get("shared_ep"))
        error = None
        try:
            act, source = select_activations(
                ctx,
                consumers,
                dict(cfg, scale_statistic=final_statistic),
                lambda: _intermediate_act_proxy(weight),
                expert=expert,
                num_experts=num_experts,
            )
        except ValueError as exc:
            if not shared:
                raise
            error, act = str(exc), None
        if shared:
            statuses = shared_status(ctx, (error, act is None))
            if any(reason for reason, _ in statuses):
                raise ValueError(f"invalid shared AWQ calibration: {statuses}")
            if any(skip for _, skip in statuses):
                act, source = None, "missing_calibration_on_ep_rank"
        if act is None:
            record_search(ctx, down, None, source=source, expert=expert, subgraph=kind)
            return None
        default_method = cfg.get("weight_method")
        if default_method is None:
            default_method = "ssz" if "ssz_step" in cfg and int(cfg["ssz_step"]) > 1 else "rtn"
        consumer_specs = []
        scoring = consumers
        if cfg.get("modelslim") and kind == "norm-linear" and len(subgraph.targets) > 3:
            scoring = subgraph.targets[:2]
            if shared and any(shared_status(ctx, any(name not in consumers for name in scoring))):
                raise ValueError("ModelSlim AWQ requires both leading Norm consumers on each EP rank")
        for module in scoring:
            if module == down and len(consumers) == 1:
                consumer_weight = weight
            else:
                if weights_store is None:
                    raise ValueError("multi-consumer AWQ search requires a WeightStore")
                consumer_weight = require_float_weight(
                    weights_store, weights_store.weight_key(module), self.name
                )
            spec = custom_spec or module_spec(
                ctx,
                module,
                default_bits=int(cfg.get("weight_bits", 4)),
                default_weight_method=str(default_method).lower(),
                default_ssz_step=int(cfg.get("ssz_step", 10)),
            )
            multiplicity = 1 / ctx.world_size if shared and ".experts." not in module else 1.0
            consumer_specs.append((consumer_weight, spec, multiplicity))
        cached_stat = ctx.extras.get("activation_statistic")
        if reference_awq and "search_statistic" not in cfg and not custom_spec:
            # The reference searches on the full calibration statistic, even
            # when only a subset of tokens is retained for scoring.
            statistics = {"statistic": final_statistic, "act_max": cached_stat}
        else:
            statistics = {
                "candidate_statistic": cfg.get("search_statistic", "abs_max"),
                "result_statistic": final_statistic,
                "result_act_max": None if cfg.get("modelslim") else cached_stat,
            }
        result = search_scales(
            act.to(ctx.device),
            consumer_specs,
            awq=True,
            search_step=float(cfg.get("search_step", 0.05 if custom_spec else 0.1)),
            quantize_activation=quantize_activation,
            beta=cfg.get("beta"),
            distributed=shared,
            act_count=ctx.extras.get("activation_statistic_count"),
            fallback_if_worse=cfg.get("fallback_if_worse", False),
            ov=subgraph.metadata if kind == "ov" else None,
            chunk_rows=cfg.get("search_chunk_rows", 256),
            modelslim=cfg.get("modelslim", False),
            keep_first_minimum=getattr(ctx.adapter, "keep_first_search_minimum", False),
            max_tokens=cfg.get("max_search_tokens", 2048),
            alpha=cfg.get("alpha"),
            **statistics,
        )
        details = {"source": source, "expert": expert, "tokens": act.shape[0]}
        if kind == "norm-linear":
            details.update(consumers=len(consumers), evaluated_consumers=len(scoring))
        if not reference_awq or kind != "up-down":
            details["subgraph"] = kind
        record_search(ctx, down, result, **details)
        logger.info(
            "AWQ {} alpha={:.2f} error={:.6f} baseline={:.6f}",
            down,
            result.alpha,
            result.error,
            result.baseline,
        )
        return result
