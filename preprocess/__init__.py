# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""Independent weight preprocessing (QuaRot / Flex Smooth / Flex AWQ-SSZ).

Run before any quantizer; output is still float HF weights so
``slimquant_ptq`` / ``model_free_ptq`` / MoE-Quant can consume it unchanged.
"""

from preprocess.online.quarot import attach_online_quarot
from preprocess.pipeline import run_preprocess

__all__ = ["attach_online_quarot", "run_preprocess"]
