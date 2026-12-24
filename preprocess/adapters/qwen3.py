# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""HF Qwen3 Dense. Q/K RMSNorm operates inside attention and stays intact."""

from preprocess.adapters.base import TiedEmbeddingAdapter


class Qwen3Adapter(TiedEmbeddingAdapter):
    name = "qwen3"

    def build_ln_fuse_map(self, cfg, num_layers=None):
        groups = {}
        for i in range(num_layers if num_layers is not None else cfg["num_hidden_layers"]):
            layer = f"model.layers.{i}"
            groups[f"{layer}.input_layernorm"] = [
                f"{layer}.self_attn.{proj}_proj" for proj in ("q", "k", "v")
            ]
            groups[f"{layer}.post_attention_layernorm"] = [
                f"{layer}.mlp.{proj}_proj" for proj in ("gate", "up")
            ]
        groups["model.norm"] = ["lm_head"]
        return groups

    def build_rotate_pairs(self, cfg, *, block_size=32, num_layers=None, num_experts=None):
        groups = self.build_ln_fuse_map(cfg, num_layers)
        right = {name: "rot" for targets in groups.values() for name in targets}
        right["model.embed_tokens"] = "rot"
        left = {}
        for i in range(num_layers if num_layers is not None else cfg["num_hidden_layers"]):
            left[f"model.layers.{i}.self_attn.o_proj"] = "rot"
            left[f"model.layers.{i}.mlp.down_proj"] = "rot"
        return [(left, right)], {
            "rot": {"size": cfg["hidden_size"], "mode": "hadamard", "block_size": block_size}
        }

    def resolve_up_down(self, up_module):
        if up_module.endswith(".mlp.up_proj"):
            return up_module.removesuffix("up_proj") + "down_proj"
        return None

    def build_ov_pairs(self, cfg):
        heads = cfg["num_attention_heads"]
        kv = cfg.get("num_key_value_heads", heads)
        if heads <= 0 or kv <= 0 or heads % kv:
            raise ValueError("Qwen3 requires num_attention_heads divisible by num_key_value_heads")
        dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
        return [
            {
                "source": f"model.layers.{i}.self_attn.v_proj",
                "target": f"model.layers.{i}.self_attn.o_proj",
                "heads": heads,
                "source_heads": kv,
                "key_dim": 0,
                "value_dim": dim,
                "num_key_value_heads": kv,
                "group_method": "mean",
            }
            for i in range(cfg["num_hidden_layers"])
        ]
