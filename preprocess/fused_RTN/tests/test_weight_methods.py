# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""W4A8 weight methods: grid, plan, packed values and expert streaming."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import torch
import yaml
from safetensors.torch import load_file, save_file

from preprocess.fused_RTN.cli import build_parser
from preprocess.fused_RTN.quant_loop import run_fused
from preprocess.fused_RTN.rtn import pack_int4_nibbles
from preprocess.fused_RTN.targets import build_quant_plan
from preprocess.quantization import QuantSpec, specs_digest

RECIPES = Path(__file__).resolve().parents[2] / "recipes"


class WeightMethodsTest(TestCase):
    def test_reference_recipe_is_the_rtn_baseline(self):
        expected = yaml.safe_load((RECIPES / "qwen4_35b_a3b_w4a8_rtn.yaml").read_text())
        self.assertEqual(yaml.safe_load((RECIPES / "recipe_reference.yaml").read_text()), expected)

    def test_clipping_oracle(self):
        generator = torch.Generator().manual_seed(1234)
        for shape in [(13, 34), (3, 7, 66)]:
            x = torch.randn(shape, generator=generator).bfloat16()
            x[..., 0, :] = 0
            x[..., 1, :] = 1
            x[..., 1, -1] = 10
            original = x.clone()
            for rounded in (True, False):
                spec = QuantSpec(4, rounded, weight_method="clipped_rtn")
                codes, scale = spec.codes_and_scale(x)
                base = x.float().abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
                grid = torch.stack([base * r for r in spec.clip_ratios])
                if rounded:
                    grid = grid.bfloat16().float()
                candidates = (x.float() / grid).round().clamp(-8, 7)
                losses = (candidates * grid - x.float()).square().sum(-1, keepdim=True)
                index = losses.argmin(0, keepdim=True)
                self.assertTrue(torch.equal(scale, torch.gather(grid, 0, index).squeeze(0)))
                self.assertTrue(torch.equal(codes, (x.float() / scale).round().clamp(-8, 7).to(torch.int8)))
                self.assertTrue((scale[..., 0, :] == grid[0, ..., 0, :]).all())
                self.assertTrue((scale[..., 1, :] < grid[0, ..., 1, :]).all())
                self.assertTrue(torch.equal(spec.weight(x), codes.float() * scale))
                for rows in (0, 1, 5):
                    out = spec.pack(x, chunk_rows=rows)
                    self.assertTrue(torch.equal(out["weight_scale"] * 16, scale))
                    self.assertTrue(torch.equal(out["weight"], pack_int4_nibbles(codes)))
                direct = QuantSpec(4, rounded)
                self.assertNotIn("clip_ratios", direct.as_plan_entry())
                identity = QuantSpec(4, rounded, weight_method="clipped_rtn", clip_ratios=[1])
                self.assertTrue(torch.equal(direct.weight(x), identity.weight(x)))
                self.assertTrue(torch.equal(x, original))

    def test_clip_plan(self):
        for grid in [[], [0.9], [1, True], [1, 1], [1, 0], [1, 0.8, 0.9], [1, float("nan")], "1"]:
            with self.subTest(grid=grid), self.assertRaises(ValueError):
                QuantSpec(4, weight_method="clipped_rtn", clip_ratios=grid)
        for bits in (8, None):
            with self.assertRaises(ValueError):
                QuantSpec(bits, weight_method="clipped_rtn")
        with self.assertRaises(ValueError):
            QuantSpec(4, clip_ratios=[1])
        spec = QuantSpec(4, weight_method="clipped_rtn")
        loaded = QuantSpec(**json.loads(json.dumps(spec.as_plan_entry())))
        self.assertEqual(spec, loaded)
        other = QuantSpec(4, weight_method="clipped_rtn", clip_ratios=[1, 0.9])
        self.assertNotEqual(specs_digest({"w": spec}), specs_digest({"w": other}))

    def test_invalid_clip_recipe_fails_before_loading_data(self):
        for options in (
            {"weight_methods": {8: "clipped_rtn"}},
            {"weight_methods": {4: "clipped_rtn"}, "weight_dtype": "fp8"},
            {"weight_methods": {4: "ssz"}, "clip_ratios": [1, 0.8]},
            {"weight_methods": {4: "clipped_rtn"}, "clip_ratios": [0.7]},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                build_quant_plan([], mq_adapter=None, user_ignore=[], force_int8=[], **options)

    def test_expert_chunks_and_resume(self):
        generator = torch.Generator().manual_seed(1234)
        source = {}
        main = "model.language_model.layers.0.mlp.experts."
        mtp = "mtp.layers.0.mlp.experts."
        for prefix in (main, mtp):
            for projection, shape in (("gate_up_proj", (3, 8, 8)), ("down_proj", (3, 8, 4))):
                source[prefix + projection] = torch.randn(shape, generator=generator).bfloat16()
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "model"
            model.mkdir()
            config = {"model_type": "qwen4_moe", "text_config": {"num_hidden_layers": 1, "num_experts": 3}}
            (model / "config.json").write_text(json.dumps(config))
            save_file(source, model / "model.safetensors")
            recipe = root / "method.yaml"
            for method in ("rtn", "ssz", "clipped_rtn"):
                cfg = yaml.safe_load((RECIPES / f"qwen4_35b_a3b_w4a8_{method}.yaml").read_text())
                recipe.write_text(yaml.safe_dump(cfg))
                for chunk in (0, 1, 2):
                    out = root / f"{method}-{chunk}"
                    args = build_parser().parse_args(
                        [
                            "--model",
                            str(model),
                            "--save-dir",
                            str(out),
                            "--preprocess-recipe",
                            str(recipe),
                            "--ep-layout",
                            "layer",
                            "--resume",
                            "--device",
                            "cpu",
                            "--expert-chunk-size",
                            str(chunk),
                            "--no-round-scale-bf16",
                        ]
                    )
                    run_fused(args)
                    values = {}
                    for shard in out.glob("*.safetensors"):
                        values.update(load_file(shard))
                    for name, weight in source.items():
                        spec = QuantSpec(4, weight_method=method) if name.startswith(main) else QuantSpec(8)
                        expected = spec.pack(weight)
                        self.assertTrue(torch.equal(values[name], expected["weight"]))
                        self.assertTrue(torch.equal(values[name + ".weight_scale"], expected["weight_scale"]))
            cfg["weight_quantization"]["clip_ratios"] = [1, 0.8]
            recipe.write_text(yaml.safe_dump(cfg))
            with self.assertRaisesRegex(ValueError, "incompatible"):
                run_fused(args)
