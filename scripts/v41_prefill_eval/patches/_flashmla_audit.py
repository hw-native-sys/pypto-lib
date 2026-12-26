# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Capture live operands for offline FlashMLA comparison in diagnostic builds."""

from pathlib import Path

import torch

_CAPTURES = {}


def remember(query, primary, primary_index, extra, extra_index, kwargs, scale, d_v, sink):
    if extra is None or query.stride(0) != 32768 or not torch.npu.is_current_stream_capturing():
        return
    case = "c2a" if extra.shape[1] == 64 else "c1a"
    if case in _CAPTURES:
        return
    _CAPTURES[case] = {
        "q": query.clone(),
        "q_stride": query.stride(),
        "indices_in_kvcache": primary_index.clone(),
        "extra_indices_in_kvcache": extra_index.clone(),
        "k_cache": primary,
        "extra_k_cache": extra,
        "sm_scale": scale,
        "d_v": d_v,
        "attn_sink": sink.clone() if sink is not None else None,
        **kwargs,
        "token_positions": kwargs["token_positions"].clone(),
    }


def dump_inputs(path: Path) -> None:
    assert set(_CAPTURES) == {"c1a", "c2a"}, tuple(_CAPTURES)
    for case, record in _CAPTURES.items():
        exported = {
            k: v.cpu() if isinstance(v, torch.Tensor) else v
            for k, v in record.items()
            if k not in ("k_cache", "extra_k_cache")
        }
        for cache_name, indices_name in (
            ("k_cache", "indices_in_kvcache"),
            ("extra_k_cache", "extra_indices_in_kvcache"),
        ):
            inds = exported[indices_name]
            cache = record[cache_name]
            pages = (inds[inds >= 0].long() // cache.shape[1]).unique()
            exported[cache_name] = {
                "pages": pages,
                "data": cache.index_select(0, pages.to(cache.device)).cpu(),
                "stride": cache.stride(),
                "shape": cache.shape,
            }
        torch.save(exported, path / f"flashmla-input-{case}.pt")
        print(f"FlashMLA live input saved for {case}: {path}", flush=True)
