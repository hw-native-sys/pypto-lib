# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Reference prefill Lightning Indexer: index keys, FP4 queries, scoring and DeepInfer's TopK contract.

The device path is the native DeepInfer port (``indexer_ops.py``); this module holds only
the golden implementations the harnesses compare against.
"""


import torch

from config import FLASH as M
from indexer_golden import (
    golden_index_key as golden_index_key,
    golden_index_query_and_weights,
    golden_index_weighted_sum,
    golden_select,
    golden_select_candidate_block_pool as golden_select_candidate_block_pool,
)
from quant import dequantize_mxfp4_cache


INDEX_TOPK = M.index_topk


def golden_prefill_indexer(
    x, qr, request_ids, index_cache, block_table, compressed_lens,
    wq_b, wq_b_scale, weights_proj, cos, sin, *,
    ks, pool_block_ids=None, c2a=False, topk=INDEX_TOPK,
):
    """Reference logical FP4 queries, BF16 rounding, and DeepInfer's prefill TopK contract.

    The score matrix and candidate blocks are request-relative. Selected IDs include the
    gathered KV base ``ks`` and keep -1 padding, as in DeepInfer's prefill TopK.
    """
    tokens = x.shape[0]
    width = int(compressed_lens.max()) if tokens else 0
    if width > block_table.shape[-1] * index_cache.shape[1]:
        raise ValueError("Prefill index length exceeds the request page table")
    scores = torch.full((tokens, width), -torch.inf, dtype=torch.float32)
    selected = torch.full((tokens, topk), -1, dtype=torch.int32)
    query, weights = golden_index_query_and_weights(x, qr, wq_b, wq_b_scale, weights_proj, cos, sin)
    keys = index_cache.flatten(0, 1).squeeze(-2)
    page_rows = index_cache.shape[1]
    torch_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for token in range(tokens):
            length = max(0, int(compressed_lens[token]))
            positions = torch.arange(length)
            if pool_block_ids is not None:
                # DeepInfer contract: negative candidate-block ids mark invalid entries, so the
                # valid count comes from the ids row itself (no separate counts tensor).
                blocks = pool_block_ids[token]
                blocks = blocks[blocks >= 0].long()
                positions = (blocks[:, None] * 8 + torch.arange(8)).flatten()
                positions = positions[(positions >= 0) & (positions < length)]
            if not positions.numel():
                continue
            pages = block_table[int(request_ids[token]), positions // page_rows]
            present = (pages >= 0) & (pages < index_cache.shape[0])
            positions, pages = positions[present], pages[present]
            physical = pages.long() * page_rows + positions % page_rows
            if c2a and length <= topk:
                selected[token, :positions.numel()] = positions.int()
                continue
            dots = (query[token].float() @ keys[physical].T.float()).bfloat16()
            values = golden_index_weighted_sum(dots, weights[token])
            scores[token, positions] = values
            chosen = golden_select(values[None, :], [positions.numel()], topk)[0]
            live = chosen >= 0
            selected[token, live] = positions[chosen[live].long()].int()
    finally:
        torch.set_num_threads(torch_threads)
    return scores, torch.where(selected >= 0, selected + ks[:, None], -1)


def compare_compressed_topk(
    actual, expected, *, inputs, actual_outputs, expected_outputs, ratio, mode, cutoff_atol, cutoff_rtol, **kwargs,
):
    """Check DeepInfer's prefill TopK contract and the supplied cutoff budget.

    Actual and expected both hold gathered compressed positions (ascending,
    ``-1`` padded). Different members are accepted only when the dropped position's score exceeds
    the replacement's by less than the cutoff budget, recomputed from the fused index cache.
    """
    from config import CP_SIZE
    from qkv_proj_rope import golden_qkv_proj_rope
    from quant import quantize_mxfp8_upward_reference, unpack_fused_index_cache

    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        return False, "Top-K shape or dtype mismatch"
    cache = actual_outputs if mode == "full" else inputs
    for rank in range(actual.shape[0]):
        active = int(inputs["q_token_count"][rank, 0]) if CP_SIZE > 1 else int(inputs["kv_token_count"][rank, 0])
        if not bool((actual[rank, active:] == -1).all()):
            return False, f"rank {rank}: Top-K padding must be -1"
        scores = None
        for row in range(active):
            ar, er = actual[rank, row], expected[rank, row]
            base_offset = int(inputs["index_ks"][rank, row])
            av = ar[ar >= 0].long() - base_offset
            ev = er[er >= 0].long() - base_offset
            if bool((ar < -1).any()) or not bool((ar[av.numel():] == -1).all()):
                return False, f"rank {rank} row {row}: invalid Top-K padding"
            if av.numel() != ev.numel() or av.unique().numel() != av.numel():
                return False, f"rank {rank} row {row}: invalid Top-K count or duplicates"
            length = int(inputs["index_klen"][rank, row])
            order = av.tolist()
            if any(position < 0 or position >= length for position in order):
                return False, f"rank {rank} row {row}: noncausal Top-K member"
            if any(a >= b for a, b in zip(order, order[1:])):
                return False, f"rank {rank} row {row}: invalid Top-K ordering"
            if mode == "reindex":
                # DeepInfer contract: negative entries mark invalid candidate blocks, so the
                # valid count is derived from the ids row itself.
                pool = {block for block in inputs["q_pool_block_ids"][rank, row].tolist() if block >= 0}
                if any(position // M.candidate_block_size not in pool for position in order):
                    return False, f"rank {rank} row {row}: Top-K outside candidate pool"
            missing, extra = sorted(set(ev.tolist()) - set(av.tolist())), sorted(set(av.tolist()) - set(ev.tolist()))
            if not missing:
                continue
            if scores is None:
                # The CP gather has already packed the local head and tail in query order.
                hidden = actual_outputs["kv_hidden"][rank, :active]
                cos = inputs["q_rope_cos"][rank, :active] if CP_SIZE > 1 else inputs["kv_rope_cos"][rank, :active]
                sin = inputs["q_rope_sin"][rank, :active] if CP_SIZE > 1 else inputs["kv_rope_sin"][rank, :active]
                _, _, latent = golden_qkv_proj_rope(
                    hidden, inputs["wq_a"][rank], inputs["wq_a_scale"][rank], inputs["wq_norm"][rank],
                    inputs["wq_b"][rank], inputs["wq_b_scale"][rank], inputs["wkv"][rank], inputs["wkv_scale"][rank],
                    inputs["wkv_norm"][rank], cos, sin, sequential_query=True,
                    mhc_quantized_input=quantize_mxfp8_upward_reference(hidden),
                )
                payload, scale = unpack_fused_index_cache(cache["index_cache"][rank])
                keys = dequantize_mxfp4_cache(payload, scale, 32, "e8m0").bfloat16()
                pool_args = {}
                if mode == "reindex":
                    pool_args = {"pool_block_ids": inputs["q_pool_block_ids"][rank, :active]}
                scores, _ = golden_prefill_indexer(
                    hidden, latent, inputs["q_request_ids"][rank, :active], keys, inputs["index_block_table"][rank],
                    inputs["index_klen"][rank, :active], inputs["w_index_q"][rank], inputs["w_index_q_scale"][rank],
                    inputs["w_index_score"][rank], cos, sin, ks=inputs["index_ks"][rank, :active],
                    c2a=ratio == 2, **pool_args,
                )
            missed = torch.sort(scores[row, missing], descending=True).values
            added = torch.sort(scores[row, extra], descending=True).values
            finite = scores[row][torch.isfinite(scores[row])]
            tolerance = cutoff_atol + cutoff_rtol * torch.maximum(missed.abs(), finite.abs().amax())
            if not bool((missed - added <= tolerance).all()):
                worst = int(torch.argmax(missed - added - tolerance))
                detail = f"missing={float(missed[worst]):.8g}, replacement={float(added[worst]):.8g}"
                return False, f"rank {rank} row {row}: Top-K cutoff {detail}, tolerance={float(tolerance[worst]):.8g}"
    return True, "causal Top-K with bounded cutoff drift"
