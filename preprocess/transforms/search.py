# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic scale search with immutable statistics and deployable quantizers."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from preprocess.fused_RTN.rtn import ssz_channelwise
from preprocess.quantization import QuantSpec, int8_codes_and_scale
from preprocess.transforms.absorb import (
    as_act_matrix,
    group_ov_scales,
    make_scales_from_alpha_beta,
)

_REFERENCE_CACHE_BYTES = 256 * 1024**2


@dataclass
class SearchResult:
    scales: torch.Tensor
    alpha: float
    beta: float
    error: float
    baseline: float
    rejected_error: float | None = None


def record_search(ctx, module, result, **extra):
    record = {"transform": ctx.extras.get("current_transform"), "module": module, "rank": ctx.rank, **extra}
    if result is None:
        record["status"] = "skipped"
    else:
        record.update(
            status="applied",
            alpha=result.alpha,
            beta=result.beta,
            error=result.error,
            baseline=result.baseline,
            scale_min=result.scales.min().item(),
            scale_max=result.scales.max().item(),
        )
        if result.rejected_error is not None:
            record.update(fallback="identity", rejected_error=result.rejected_error)
    ctx.extras.setdefault("quality_records", []).append(record)


def shared_status(ctx, payload):
    if not ctx.extras.get("shared_ep"):
        return [payload]
    import torch.distributed as dist

    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, payload)
    return gathered


def modelslim_awq_activation(x):
    """Match 872a754 W4A8/W8A8 DynamicFakeQuantLinear.forward on [tokens, K].

    Despite the per_token qconfig label, this IR reduces over dim=0.
    Keep this behaviour confined to the reference AWQ search.
    """
    scale = (x.abs().amax(0) / 127).clamp_min(torch.finfo(torch.float32).eps)
    return (x / scale).round().clamp(-128, 127) * scale


def grid(step):
    if not math.isfinite(step) or not 0 < step <= 1:
        raise ValueError("search_step must be in (0, 1]")
    return sorted({0.0, 1.0, *(round(i * step, 8) for i in range(1, math.ceil(1 / step)))})


@torch.no_grad()
def search_scales(
    act,
    consumers,
    *,
    search_step=0.1,
    awq=False,
    act_max=None,
    weight_max=None,
    max_tokens=2048,
    distributed=False,
    statistic="abs_max",
    alpha=None,
    beta=None,
    act_count=None,
    candidate_statistic=None,
    result_statistic=None,
    result_act_max=None,
    keep_first_minimum=False,
    ov=None,
    quantize_activation=True,
    fallback_if_worse=False,
    modelslim=False,
    chunk_rows=256,
):
    """Each consumer is (weight, QuantSpec[, loss_weight]).

    Statistics use every input token and every requested consumer. Only loss
    evaluation is subsampled. The returned scale is the exact evaluated scale.
    Distributed callers must enter with the same shared subgraph and grid.
    """
    if modelslim:
        keep_first_minimum = False
    consumers = list(consumers)
    prepared = None
    validation_error = None
    try:
        a = as_act_matrix(act)
        if not a.numel() or not torch.isfinite(a).all():
            raise ValueError("Flex requires nonempty finite activation samples")
        if statistic not in ("abs_max", "abs_mean"):
            raise ValueError(f"unsupported activation statistic: {statistic}")
        if candidate_statistic is None:
            candidate_statistic = statistic
        if result_statistic is None:
            result_statistic = candidate_statistic
        if candidate_statistic not in ("abs_max", "abs_mean"):
            raise ValueError(f"unsupported candidate activation statistic: {candidate_statistic}")
        if result_statistic not in ("abs_max", "abs_mean"):
            raise ValueError(f"unsupported result activation statistic: {result_statistic}")

        def channel_statistic(kind, cached):
            if cached is not None:
                return cached.to(a, copy=distributed)
            return a.abs().amax(0) if kind == "abs_max" else a.abs().mean(0)

        candidate_am = channel_statistic(candidate_statistic, act_max)
        shared_statistic = result_statistic == candidate_statistic and result_act_max is None
        result_am = candidate_am if shared_statistic else channel_statistic(result_statistic, result_act_max)
        if not consumers:
            raise ValueError("Flex search needs at least one consumer")
        wm = torch.zeros(a.shape[-1], device=a.device)
        for item in consumers:
            w, spec = item[:2]
            if w.shape[-1] != a.shape[-1] or not torch.isfinite(w).all():
                raise ValueError("Flex consumer shape mismatch or nonfinite weight")
            if not isinstance(spec, QuantSpec):
                raise TypeError("Flex consumers require QuantSpec")
            wm = torch.maximum(wm, w.detach().float().reshape(-1, w.shape[-1]).abs().amax(0).to(a))
        wm = wm if weight_max is None else weight_max.to(a, copy=distributed)
        if (
            wm.shape != candidate_am.shape
            or candidate_am.shape != a.shape[-1:]
            or result_am.shape != candidate_am.shape
        ):
            raise ValueError("Flex channel statistics have incorrect dimensions")
        if (
            not torch.isfinite(wm).all()
            or not torch.isfinite(candidate_am).all()
            or not torch.isfinite(result_am).all()
        ):
            raise ValueError("nonfinite Flex channel statistics")
        if max_tokens is not None and int(max_tokens) < 0:
            raise ValueError("max_search_tokens must be nonnegative or None")
        if act_count is not None and (not math.isfinite(act_count) or act_count <= 0):
            raise ValueError("activation statistic count must be positive")
        if type(chunk_rows) is not int or chunk_rows <= 0:
            raise ValueError("search_chunk_rows must be a positive integer")
        values = grid(search_step)
        for value in (alpha, beta):
            if value is not None and not 0 <= value <= 1:
                raise ValueError("Flex alpha and beta must be in [0, 1]")
        if awq and beta not in (None, 0):
            raise ValueError("Flex AWQ-SSZ fixes beta at zero")
        prepared = a, candidate_am, result_am, wm, values
    except Exception as exc:  # noqa: BLE001 - relay any failure to peers before all_reduce
        validation_error = exc
    if distributed:
        import torch.distributed as dist

        # All ranks must issue the same reductions, including when one rank
        # lacks cached statistics. Agree on the reduction layout up front.
        checks = [None] * dist.get_world_size()
        layout = (
            None
            if validation_error
            else (
                candidate_statistic,
                result_statistic,
                shared_statistic,
                a.shape[-1],
                alpha,
                beta,
                awq,
                search_step,
                modelslim,
                chunk_rows,
                keep_first_minimum,
                quantize_activation,
                fallback_if_worse,
            )
        )
        dist.all_gather_object(checks, (repr(validation_error) if validation_error else None, layout))
        errors = [error for error, _ in checks]
        if any(errors):
            raise ValueError(f"shared Flex validation failed: {errors}")
        if any(other != layout for _, other in checks):
            raise ValueError("shared Flex statistics differ across ranks")
    elif validation_error:
        raise validation_error
    a, candidate_am, result_am, wm, values = prepared
    if distributed:
        dist.all_reduce(wm, op=dist.ReduceOp.MAX)
        if candidate_statistic == "abs_mean":
            count = torch.tensor(
                float(act_count if act_count and act_max is not None else len(a)), device=a.device
            )
            candidate_am = candidate_am * count
            dist.all_reduce(candidate_am)
            dist.all_reduce(count)
            candidate_am /= count
        else:
            dist.all_reduce(candidate_am, op=dist.ReduceOp.MAX)
        if shared_statistic:
            result_am = candidate_am
        elif result_statistic == "abs_mean":
            count = torch.tensor(
                float(act_count if act_count and result_act_max is not None else len(a)), device=a.device
            )
            result_am = result_am * count
            dist.all_reduce(result_am)
            dist.all_reduce(count)
            result_am /= count
        else:
            dist.all_reduce(result_am, op=dist.ReduceOp.MAX)
    # ``0`` and ``None`` mean that every retained calibration token is used.
    # This is needed to reproduce ModelSlim's full-buffer search and avoids a
    # hidden second sampling policy in the transform layer.
    if max_tokens not in (None, 0) and len(a) > int(max_tokens):
        indices = torch.linspace(0, len(a) - 1, int(max_tokens), device=a.device).long()
        a = a[indices]

    # The floating output is independent of the candidate scale. Keep it for
    # the whole search when the buffer is small; larger searches retain the
    # previous streaming behavior rather than growing device memory without
    # bound. The Kimi online recipe's 1024-token budget fits this cache.
    reference_bytes = (
        len(a) * a.element_size() * sum(item[0].numel() // item[0].shape[-1] for item in consumers)
    )
    references = None
    if reference_bytes <= _REFERENCE_CACHE_BYTES:
        references = []
        for item in consumers:
            rows = item[0].reshape(-1, item[0].shape[-1])
            chunks = []
            for start in range(0, len(rows), chunk_rows):
                expected = a @ rows[start : start + chunk_rows].to(a.device).float().T
                chunks.append((expected, expected.double().square().sum()))
            references.append(chunks)

    def evaluate(scales):
        totals = torch.zeros(2, device=a.device, dtype=torch.float64)
        normalized = a / scales
        quantized_activations = {}
        for consumer_index, item in enumerate(consumers):
            raw, spec = item[:2]
            loss_weight = item[2] if len(item) == 3 else 1.0
            # Consumers with the same quantization spec share activation QDQ.
            integer_gemm = spec.bf16_output and quantize_activation and not modelslim
            key = (spec.bits is None, spec.weight_dtype, integer_gemm)
            qa = quantized_activations.get(key)
            if qa is None:
                if integer_gemm:
                    qa = int8_codes_and_scale(normalized)
                elif modelslim and awq and quantize_activation and spec.bits is not None:
                    qa = modelslim_awq_activation(normalized)
                else:
                    qa = spec.activation(normalized) if quantize_activation else normalized
                quantized_activations[key] = qa
            rows = raw.reshape(-1, raw.shape[-1])
            for chunk_index, start in enumerate(range(0, len(rows), chunk_rows)):
                original = rows[start : start + chunk_rows].to(a.device)
                w = original.float()
                # Absorption writes back in the checkpoint dtype before RTN.
                scaled = (w * scales).to(original.dtype)
                if references is None:
                    expected = a @ w.T
                    reference_norm = expected.double().square().sum()
                else:
                    expected, reference_norm = references[consumer_index][chunk_index]
                if integer_gemm:
                    actual = spec.simulate_gemm(qa, spec.codes_and_scale(scaled))
                elif modelslim and awq and spec.weight_method == "ssz":
                    codes, scale = ssz_channelwise(
                        scaled, spec.bits, step=spec.ssz_step, round_scale_bf16=False, modelslim=True
                    )
                    actual = qa @ (codes.float() * scale).T
                else:
                    actual = qa @ spec.weight(scaled).T
                totals[0] += (actual - expected).double().square().sum() * loss_weight
                totals[1] += reference_norm * loss_weight
        if distributed:
            import torch.distributed as dist

            dist.all_reduce(totals)
        score = (totals[0] / totals[1].clamp(min=1e-24)).sqrt().item()
        if not math.isfinite(score):
            raise ValueError("nonfinite Flex reconstruction error")
        return score

    ones = torch.ones_like(candidate_am)
    baseline = evaluate(ones)
    best = SearchResult(ones, 0.0, 0.0, baseline, baseline)
    # Explicit coefficients constrain the search. An unconstrained identity
    # candidate must not silently override a user's fixed alpha or beta.
    if alpha is not None or (not awq and (beta is not None or modelslim)):
        best = None

    def scales_for(stat, av, bv, *, deploy=False):
        if modelslim and not deploy:
            # The reference scores ungrouped scales before OV compensation.
            return stat.clamp_min(1e-5).pow(av) * wm.clamp_min(1e-5).pow(-bv)
        if modelslim and ov and ov.get("group_method") == "max":
            layout = {
                "heads": ov["heads"],
                "value_dim": ov["value_dim"],
                "num_key_value_heads": ov.get("num_key_value_heads"),
                "group_method": "max",
            }
            return make_scales_from_alpha_beta(
                group_ov_scales(stat, **layout), group_ov_scales(wm, **layout), av, bv
            )
        scales = make_scales_from_alpha_beta(stat, wm, av, bv)
        if ov:
            scales = group_ov_scales(
                scales,
                heads=ov["heads"],
                value_dim=ov["value_dim"],
                num_key_value_heads=ov.get("num_key_value_heads"),
                group_method=ov.get("group_method"),
            )
        return scales

    def consider(av, bv):
        nonlocal best
        if not 0 <= av <= 1 or not 0 <= bv <= 1:
            raise ValueError("Flex alpha and beta must be in [0, 1]")
        s = scales_for(candidate_am, av, bv)
        error = baseline if av == bv == 0 else evaluate(s)
        # Some checkpoints keep the first minimum, including the unscaled
        # baseline. ModelSlim's default instead takes the last grid value.
        if best is None or error < best.error or (not keep_first_minimum and error == best.error):
            best = SearchResult(s.detach().clone(), av, bv, error, baseline)

    for av in [float(alpha)] if alpha is not None else values:
        consider(av, 0.0 if awq else (float(beta) if beta is not None else 1 - av))
    if not awq and beta is None:
        fixed_alpha = float(alpha) if alpha is not None else best.alpha
        for bv in values:
            consider(fixed_alpha, bv)
    # Only recipes with separate search and deployment statistics need to
    # rebuild and re-evaluate the selected scale.
    if modelslim or (not shared_statistic and not torch.equal(candidate_am, result_am)):
        final_scales = scales_for(result_am, best.alpha, best.beta, deploy=True)
        final_error = evaluate(final_scales)
        best = SearchResult(final_scales.detach().clone(), best.alpha, best.beta, final_error, baseline)
    if fallback_if_worse and best.error > baseline:
        return SearchResult(ones, 0.0, 0.0, baseline, baseline, rejected_error=best.error)
    return best
