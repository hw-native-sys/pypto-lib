# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run Qwen3.5-0.8B text prefill and decode with the shared Qwen kernels."""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from models.qwen3_5_0_8b import decode_fwd, prefill_text_fwd
from models.qwen3_5_0_8b.config import QWEN3_5_0_8B
from models.qwen3_5_0_8b.weights import load_checkpoint
from models.qwen3_5_common import text_runtime


def text_forward(prompts, weights, *, device=0, sim=False, packed=False, decode_steps=0, check=False):
    """Return one FP32 logit row per request after its final token."""
    return text_runtime.text_forward(
        prompts, weights, config=QWEN3_5_0_8B,
        build_prefill=prefill_text_fwd.build_l3_kernel, build_decode=decode_fwd.build_l3_kernel,
        device=device, sim=sim, packed=packed, decode_steps=decode_steps, check=check,
    )


def main():
    text_runtime.run_cli(__doc__, load_checkpoint, text_forward)


if __name__ == "__main__":
    main()
