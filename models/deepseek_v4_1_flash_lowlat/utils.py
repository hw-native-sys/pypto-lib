# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Shared host utilities for DeepSeek V4.1 Flash low-latency decode operators."""

import inspect

import pypto.language as pl
import torch

from golden import TensorSpec


def operator_specs(entry, initial):
    """Build golden TensorSpecs from a JIT entry's type annotations."""
    types = {
        pl.UINT8: torch.uint8,
        pl.BF16: torch.bfloat16,
        pl.FP32: torch.float32,
        pl.INT32: torch.int32,
        pl.INT64: torch.int64,
        pl.FP8E4M3FN: torch.float8_e4m3fn,
        pl.FP8E8M0: torch.float8_e8m0fnu,
    }
    annotations = inspect.get_annotations(entry._func, eval_str=True)
    return [
        TensorSpec(
            name,
            list(annotations[name].shape),
            types[annotations[name].dtype],
            init_value=initial.get(name),
        )
        for name in entry.param_names
    ]
