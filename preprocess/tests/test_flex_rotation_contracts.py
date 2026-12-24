# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Check transformation contracts separately from language-model quality."""

import pytest
import torch
from safetensors.torch import load_file

from preprocess.adapters.deepseek_v3 import DeepSeekV3Adapter
from preprocess.fused_RTN.layer_quarot import LayerQuaRotSession
from preprocess.fused_RTN.stores import DeviceWeightStore
from preprocess.quantization import QuantSpec
from preprocess.transforms.base import PreprocessContext
from preprocess.transforms.flex_awq_ssz import FlexAwqSszTransform
from preprocess.transforms.flex_smooth import FlexSmoothTransform
from preprocess.transforms.hadamard import QuaRotMode, create_rot
from preprocess.transforms.quarot import QuaRotTransform
from preprocess.transforms.search import search_scales
from preprocess.transforms.subgraph import resolve_subgraphs

PREFIX = "model.layers.0"
ATTN = PREFIX + ".self_attn"
MLP = PREFIX + ".mlp"


def _ctx(recipe):
    cfg = {
        "num_hidden_layers": 1,
        "first_k_dense_replace": 1,
        "hidden_size": 8,
        "q_lora_rank": None,
        "kv_lora_rank": 4,
        "num_attention_heads": 2,
        "qk_nope_head_dim": 2,
        "v_head_dim": 4,
    }
    return PreprocessContext("", cfg, recipe, torch.device("cpu"), adapter=DeepSeekV3Adapter())


def _weights():
    g = torch.Generator().manual_seed(72)
    shapes = {
        f"{ATTN}.kv_b_proj": (12, 4),
        f"{ATTN}.o_proj": (8, 8),
        f"{ATTN}.kv_a_layernorm": (4,),
        f"{ATTN}.kv_a_proj_with_mqa": (4, 8),
        f"{ATTN}.q_proj": (8, 8),
        f"{PREFIX}.input_layernorm": (8,),
        f"{PREFIX}.post_attention_layernorm": (8,),
        f"{MLP}.gate_proj": (12, 8),
        f"{MLP}.up_proj": (12, 8),
        f"{MLP}.down_proj": (8, 12),
        "model.norm": (8,),
        "model.embed_tokens": (16, 8),
        "lm_head": (16, 8),
    }
    tensors = {name + ".weight": torch.randn(shape, generator=g) for name, shape in shapes.items()}
    tensors[ATTN + ".kv_b_proj.bias"] = torch.randn(12, generator=g)
    return DeviceWeightStore(tensors)


def test_ov_rotation_matches_streaming_without_changing_keys(tmp_path):
    ctx = _ctx({"quarot": {"block_size": 4, "rotate_ov": True}})
    full, streamed, plain = _weights(), _weights(), _weights()
    QuaRotTransform().apply(plain, _ctx({"quarot": {"block_size": 4}}))
    QuaRotTransform().apply(full, ctx)
    session = LayerQuaRotSession(
        pp_adapter=ctx.adapter, text_config=ctx.config, recipe=ctx.recipe, device=ctx.device
    )
    session.apply_job_non_layer(streamed, ctx)
    session.apply_layer(streamed, ctx, 0)
    for key in full.names():
        torch.testing.assert_close(full.get(key), streamed.get(key), rtol=0, atol=0)
    for suffix in (".weight", ".bias"):
        key = ATTN + ".kv_b_proj" + suffix
        a, b = (store.get(key).view(2, 6, -1) for store in (full, plain))
        torch.testing.assert_close(a[:, :2], b[:, :2], rtol=0, atol=0)
        assert not torch.equal(a[:, 2:], b[:, 2:])
    session.export_rotation(tmp_path)
    r = load_file(tmp_path / "optional/quarot.safetensors")["global_rotation"]
    torch.testing.assert_close(r.T @ r, torch.eye(8))
    ctx.recipe["quarot"]["export_extra_info"] = False
    session.export_rotation(tmp_path / "disabled")
    assert not (tmp_path / "disabled/optional/quarot.safetensors").exists()


def test_ov_rejects_missing_projection_before_mutation():
    ctx = _ctx({"quarot": {"block_size": 4, "rotate_ov": True}})
    store = DeviceWeightStore({ATTN + ".kv_b_proj.weight": torch.randn(12, 4)})
    with pytest.raises(ValueError, match="both MLA projections"):
        QuaRotTransform().apply(store, ctx)
    assert not store.dirty


@pytest.mark.parametrize("step", [1, 2, 3])
def test_shifted_hadamard_reproduces_permutation(step):
    r = create_rot(QuaRotMode.HADAMARD, 24, block_size=8)
    p = torch.eye(24).roll(3, dims=1)
    expected = r @ p @ r
    if step >= 2:
        expected = expected @ p.T @ r.T
    if step == 3:
        expected = expected @ p @ r @ p.T @ r.T
    actual = create_rot(QuaRotMode.BLOCK_HADAMARD_SHIFTED, 24, block_size=8, shift=3, rot_step=step)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.T @ actual, torch.eye(24), atol=1e-6, rtol=1e-6)


def test_priority_and_atomic_exclusions():
    cfg = {"include": None, "enable_subgraph_type": ["norm-linear", "ov", "up-down"]}
    ctx, store = _ctx({}), _weights()
    graphs = resolve_subgraphs(store, ctx, cfg)
    assert [g.kind for g in graphs] == ["up-down", "ov", "norm-linear", "norm-linear", "norm-linear"]
    assert all(g.source != ATTN + ".kv_a_layernorm" for g in graphs)
    cfg["exclude"] = [MLP + ".up_proj", ATTN + ".o_proj.weight"]
    assert [g.source for g in resolve_subgraphs(store, ctx, cfg)] == [
        PREFIX + ".input_layernorm",
        ATTN + ".kv_a_layernorm",
        "model.norm",
    ]
    cfg.update(include=MLP + ".down_proj", exclude=None)
    (graph,) = resolve_subgraphs(store, ctx, cfg)
    assert graph.kind == "up-down"
    with pytest.raises(ValueError, match="unknown Flex"):
        resolve_subgraphs(store, ctx, {"enable_subgraph_type": ["typo"]})


def test_awq_qconfig_weight_only_and_real_shared_consumer():
    spec = {"weight": {"dtype": "int4", "scope": "per_channel", "method": "ssz", "ext": {"step": 3}}}
    cfg = {
        "qconfig": spec,
        "alpha": 0.75,
        "enable_subgraph_type": ["norm-linear"],
        "use_calib_acts": True,
        "include": MLP + ".up_proj",
    }
    ctx, store = _ctx({"flex_awq_ssz": cfg}), _weights()
    act = torch.randn(16, 8) * torch.arange(1, 9)
    ctx.act_stats = {MLP + ".up_proj": act}
    weights = [store.get(MLP + "." + name + ".weight") for name in ("gate_proj", "up_proj")]
    expected = search_scales(
        act,
        [(w, QuantSpec(4, weight_method="ssz", ssz_step=3)) for w in weights],
        awq=True,
        alpha=0.75,
        result_statistic="abs_mean",
        quantize_activation=False,
    )
    FlexAwqSszTransform().apply(store, ctx)
    (record,) = ctx.extras["quality_records"]
    assert record["error"] == pytest.approx(expected.error)
    assert record["alpha"] == 0.75 and record["beta"] == 0
    torch.testing.assert_close(store.get(MLP + ".gate_proj.weight"), weights[0] * act.abs().mean(0).pow(0.75))
    spec["weight"]["scope"] = "per_group"
    with pytest.raises(ValueError, match="per_channel"):
        FlexAwqSszTransform().apply(store, ctx)


def test_guard_checks_the_scale_actually_absorbed():
    gen = torch.Generator().manual_seed(15)
    act = torch.randn(32, 8, generator=gen)
    consumers = [(torch.randn(8, 8, generator=gen), QuantSpec(4))]
    bad = torch.tensor([1e4] + [1.0] * 7)
    result = search_scales(act, consumers, awq=True, alpha=1, result_act_max=bad)
    assert result.error > result.baseline
    guarded = search_scales(act, consumers, awq=True, alpha=1, result_act_max=bad, fallback_if_worse=True)
    assert guarded.error == result.baseline and guarded.rejected_error == result.error
    assert torch.equal(guarded.scales, torch.ones_like(bad))
    with pytest.raises(ValueError, match="beta"):
        search_scales(act, consumers, awq=True, beta=0.3)


@pytest.mark.parametrize("method", ["max", "mean"])
def test_ov_search_scores_the_grouped_scale(method):
    act = torch.arange(1, 9).float()[None, :]
    weight = torch.randn(4, 8)
    spec = QuantSpec(8)
    result = search_scales(
        act,
        [(weight, spec)],
        alpha=1,
        beta=0,
        ov={
            "heads": 4,
            "num_key_value_heads": 2,
            "value_dim": 2,
            "group_method": method,
        },
    )
    expected = act.view(2, 2, 2)
    expected = expected.amax(1) if method == "max" else expected.mean(1)
    scales = expected.repeat_interleave(2, 0).flatten()
    torch.testing.assert_close(result.scales, scales)
    pred = spec.activation(act / scales) @ spec.weight(weight * scales).T
    ref = act @ weight.T
    assert result.error == pytest.approx(((ref - pred).norm() / ref.norm()).item(), abs=1e-7)


def test_smooth_accepts_plan_and_fixed_coefficients():
    cfg = {
        "alpha": 1,
        "beta": 0,
        "use_calib_acts": True,
        "search_use_plan": True,
        "include": MLP + ".up_proj",
    }
    ctx, store = _ctx({"flex_smooth_quant": cfg}), _weights()
    act = torch.randn(24, 8)
    ctx.act_stats = {MLP + ".up_proj": act}
    target = MLP + ".gate_proj"
    ctx.extras["quant_specs"] = {target: QuantSpec(4)}
    weights = [store.get(MLP + "." + name + ".weight") for name in ("gate_proj", "up_proj")]
    expected = search_scales(
        act, [(weights[0], QuantSpec(4)), (weights[1], QuantSpec(None))], alpha=1, beta=0
    )
    FlexSmoothTransform().apply(store, ctx)
    (record,) = ctx.extras["quality_records"]
    assert record["alpha"] == 1 and record["beta"] == 0
    assert record["error"] == pytest.approx(expected.error)
