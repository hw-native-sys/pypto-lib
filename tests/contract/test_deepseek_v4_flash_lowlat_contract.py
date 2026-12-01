# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


import torch

from models.deepseek_v4_flash_lowlat.config import DEFAULT_MAX_SEQ_LEN
from models.deepseek_v4_flash_lowlat.resident_layouts import (
    ATTENTION_LAYOUT,
    DRAFTER_KV_LAYOUT,
    DRAFTER_KV_SHAPE,
    DRAFTER_MAIN_LAYOUT,
    DRAFTER_MAIN_SHAPE,
    TARGET_EXPERT_LAYOUT,
    attention_rank_specs,
)


def test_lowlat_default_context_capacity() -> None:
    assert DEFAULT_MAX_SEQ_LEN == 1_048_576


def test_lowlat_attention_rank_layout() -> None:
    assert ATTENTION_LAYOUT == "5-weight-static-attention-contiguous-nz-v1"
    assert attention_rank_specs() == {
        "s_wq_b": ((44032, 32768), torch.int8),
        "s_wo_a_shard": ((43, 1024, 4096), torch.bfloat16),
        "s_wo_b_shard": ((176128, 1024), torch.int8),
        "s_wq_a": ((176128, 1024), torch.bfloat16),
        "s_csa_idx_wq_b": ((21504, 8192), torch.int8),
    }


def test_lowlat_resident_drafter_and_expert_layouts() -> None:
    assert DRAFTER_MAIN_LAYOUT == "drafter-main-nz-bf16-n128-k512"
    assert DRAFTER_MAIN_SHAPE == (4096, 12288)
    assert DRAFTER_KV_LAYOUT == "ND"
    assert DRAFTER_KV_SHAPE == (12288, 512)
    assert TARGET_EXPERT_LAYOUT == "target-expert-nz-w1-w3-w2-interleaved-v1"
