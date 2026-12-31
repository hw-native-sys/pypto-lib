# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU contracts for single-request pure-TP prefill and retained decode caches."""

import pytest
import torch

from models.deepseek_v4_1_flash_lowlat import decode_metadata as state
from models.deepseek_v4_1_flash_lowlat import engram
from models.deepseek_v4_1_flash_lowlat import prefill_fwd as fwd
from models.deepseek_v4_1_flash_lowlat.config import DECODE_SEQ, TP_SIZE
from models.deepseek_v4_1_flash_lowlat.cpu_reference import activation
from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state
from models.deepseek_v4_1_flash_lowlat.qkv_proj_rope import golden_window_publish
from models.deepseek_v4_1_flash_lowlat.quant import pack_fp8_nz, pack_mx_b_scale
from models.deepseek_v4_1_flash_lowlat.rmsnorm import golden_rms_norm
from models.deepseek_v4_1_flash_lowlat.rope_tables import prepare_forward_rope_tables


@pytest.mark.parametrize("chunks", [(16384,), (4096,) * 4, (8192,) * 2, (4095, 4096, 8193)])
def test_chunk_equivalence(chunks):
    tokens = (torch.arange(16384) * 179 + 27) % fwd.VOCAB
    limit = len(tokens) + DECODE_SEQ
    reference = fwd.prepare_prefill_inputs(
        prompt_ids=tokens, capacity=len(tokens), max_seq_len=limit, dspark=True, tp_size=8
    )
    expected_ids = reference["engram_ids"].view(2, len(tokens), -1)
    ring = reference["target_window_table"].numel() * 128
    start, previous = 0, None
    for size in chunks:
        end = start + size
        plan = fwd.prepare_prefill_inputs(
            prompt_ids=tokens[start:end],
            capacity=size,
            start_pos=start,
            max_seq_len=limit,
            cache_state=previous,
            dspark=True,
            tp_size=8,
        )
        if previous is not None:
            for key in (
                "window_cache_pool",
                "compressed_cache_pool",
                "index_cache_pool",
                "state_cache_pool",
                "draft_window_cache",
            ):
                assert plan[key] is previous[key]
        assert torch.equal(plan["engram_ids"].reshape(2, size, -1), expected_ids[:, start:end])
        positions = torch.arange(start, end)
        expected_pairs = torch.where(positions % 2 == 1, positions // 2, -1)
        assert torch.equal(plan["c2a_compressed_slots"], expected_pairs)
        assert torch.equal(plan["c1a_compressed_slots"], positions)
        for key in ("c1a_compressed_slots", "c2a_compressed_slots"):
            assert torch.equal(plan[key], reference[key][start:end])
        retained = torch.where(positions >= end - 128, positions % ring, -1)
        assert torch.equal(plan["window_slots"][0], retained)
        assert torch.equal(plan["window_slots"][1], retained)
        assert torch.equal(plan["draft_context_slots"], retained)
        history = torch.arange(max(0, start - 127), start) % ring
        for stage in range(2):
            live = plan["history_slots"][stage]
            assert torch.equal(live[live >= 0], history)
            main = plan["main_slots"][stage]
            assert torch.equal(main[main >= 0], torch.arange(end // (2 - stage)))
            assert torch.equal(
                plan["q_rows"][:, stage].flatten()[plan["restore_indices"][stage].long()], torch.arange(size)
            )
            assert torch.equal(
                plan["q_positions"][:, stage].flatten()[plan["restore_indices"][stage].long()], positions
            )
        assert torch.equal(
            plan["draft_slots"][plan["draft_slots"] >= 0].sort().values, retained[retained >= 0].sort().values
        )
        if start % 2:
            assert plan["c2a_compressed_slots"][0] == start // 2
        previous, start = plan, end
    assert torch.equal(previous["window_slots"][:, -128:], reference["window_slots"][:, -128:])
    assert torch.equal(previous["draft_context_slots"][-128:], reference["draft_context_slots"][-128:])


def test_engram_history_matches_decode():
    values = engram.hash_inputs()
    values["hash_ids"] = torch.empty((TP_SIZE, 2, engram.T_PAD, engram.N_HASH_COLS), dtype=torch.int32)
    engram.golden_hash(values)
    expected = values["hash_ids"].view(TP_SIZE, 2, engram.T_PAD, -1)[0]
    slot = int(values["slots"][0])
    ids = fwd.compute_prefill_engram_ids(
        values["tokens"][slot, : values["widths"][0]],
        values["history"][slot],
        values["token_map"],
        values["multipliers"],
        values["primes"],
        values["offsets"],
        capacity=engram.T_PAD,
    )
    assert torch.equal(ids.view_as(expected), expected)


def test_replay_and_handoff():
    tokens = torch.arange(513)
    limit = len(tokens) + DECODE_SEQ
    plan = fwd.prepare_prefill_inputs(
        prompt_ids=tokens, capacity=544, replay_lens=[17], dspark=True, max_seq_len=limit
    )
    handoff = init_decode_handoff_state(tokens, 123, limit)
    meta = handoff["state_meta"]
    assert state.STATE_ENGRAM_HISTORY_START == 7
    assert torch.equal(meta[0, 0, 7:10], tokens[-3:].flip(0))
    assert (meta[..., state.STATE_DRAFT_COUNT] == 0).all()
    assert (handoff["state_tokens"][..., 0] == 123).all()
    assert (meta[..., state.STATE_COMMITTED] == len(tokens)).all()
    for key in (
        "target_window_table",
        "target_c2a_table",
        "target_c1a_table",
        "draft_table",
        "state_block_table",
    ):
        assert torch.equal(handoff[key][0], plan[key])
    assert torch.equal(plan["position_ids"][1, :17], tokens[-17:])
    assert torch.equal(plan["replay_rows"][:17], tokens[-17:])
    assert (plan["history_slots"][1] == -1).all()
    assert (plan["draft_context_slots"] >= 0).sum() == 17
    assert (plan["window_indices"][1, 0] >= 0).sum() == 1
    assert plan["logit_rows"].ge(0).sum() == 1
    assert plan["main_slots"][1, -1] == 512
    assert plan["counts"][2:].sum() == 17
    p = handoff["target_c1a_table"].shape[-1]
    w = handoff["target_window_table"].shape[-1]
    shapes = {
        "window_cache_pool": (40 * w, 128, 1, 544),
        "compressed_cache_pool": (5 * p, 64, 1, 320),
        "index_cache_pool": (5 * p, 64, 1, 64),
        "index_cache_scale_pool": (5 * p, 64, 1, 4),
        "state_cache_pool": (3, 8, 1024),
        "draft_window_cache": (3, w, 128, 1, 544),
    }
    fwd.validate_prefill_caches(plan, max_seq_len=limit, dspark=True)
    for name, shape in shapes.items():
        assert tuple(plan[name].shape) == shape
        with pytest.raises(ValueError):
            fwd.validate_prefill_caches({**plan, name: plan[name][..., :-1]}, dspark=True)
    assert plan["index_cache_scale_pool"].dtype == torch.float8_e8m0fnu
    stacked = {
        name: plan[name].unsqueeze(0).repeat(TP_SIZE, *([1] * len(shape))) for name, shape in shapes.items()
    }
    fwd.validate_prefill_caches(stacked, max_seq_len=limit, dspark=True)
    with pytest.raises(ValueError):
        fwd.validate_prefill_caches(plan, max_seq_len=p * 128 + 1)


@pytest.mark.parametrize("tp", [2, 8])
def test_engram_dense(tp):
    rng = torch.Generator().manual_seed(71)

    def integer(shape):
        return torch.randint(-4, 5, shape, generator=rng)

    width = 128
    codes = torch.randint(124, 130, (tp, 16, 8), generator=rng, dtype=torch.uint8)
    data = integer((tp, 16, 256)).to(torch.float8_e4m3fn)
    ids = torch.arange(72).reshape(3, 24) % (tp * 16)
    w = integer((6144, 5 * width)).to(torch.float8_e4m3fn)
    scales = torch.randint(119, 124, (192, 5 * width), generator=rng, dtype=torch.uint8)
    gain = torch.randn(4, width, generator=rng)
    x = torch.randn(3, 4, width, generator=rng).bfloat16()
    packed = [pack_mx_b_scale(s) for s in scales.chunk(tp, 1)]
    actual = fwd.golden_prefill_engram(x, ids, data.view(torch.uint8), codes, w.chunk(tp, 1), packed, gain)
    values = data.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, -1)
    gathered = values.flatten(0, 1)[ids].flatten(1)
    dense = w.float() * torch.exp2(scales.float() - 127).repeat_interleave(32, 0)
    projected = (activation(gathered) @ dense).bfloat16().float().view(3, 5, width)

    def norm(value):
        return value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6)

    dot = (norm(x.float()) * norm(projected[:, :4]) * gain).sum(-1, keepdim=True) / width**0.5
    gate = torch.sigmoid(dot.abs().clamp_min(1e-6).sqrt().copysign(dot))
    expected = (x.float() + gate * projected[:, 4:]).bfloat16()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_draft_bytes():
    rng = torch.Generator().manual_seed(79)

    def weight(k, n):
        raw = torch.randint(-3, 4, (k, n), generator=rng).to(torch.float8_e4m3fn)
        codes = torch.randint(120, 124, (k // 32, n), generator=rng, dtype=torch.uint8)
        dense = raw.float() * torch.exp2(codes.float() - 127).repeat_interleave(32, 0)
        return pack_fp8_nz(raw), pack_mx_b_scale(codes), dense

    hidden = torch.randn(7, 384, generator=rng).bfloat16()
    main, scales, dense = weight(384, 128)
    gamma = torch.randn(128, generator=rng).bfloat16()
    kv, ks, weights = map(torch.stack, zip(*(weight(128, 512) for _ in range(3))))
    norm = torch.randn(3, 512, generator=rng).bfloat16()
    positions = torch.arange(125, 132)
    slots = torch.tensor([-1, 126, 127, 128, 129, 130, -1])
    cos, sin = prepare_forward_rope_tables(132)
    cache = torch.full((3, 2, 128, 1, 544), 165, dtype=torch.uint8)
    expected = cache.clone()
    fwd.golden_publish_draft_kv(
        hidden, main, scales, gamma, kv, ks, norm, cos[0], sin[0], positions, slots, cache
    )
    x = golden_rms_norm((activation(hidden) @ dense).bfloat16(), gamma)
    for i in range(3):
        target = expected[i].view(1, -1, 1, 544)
        golden_window_publish(
            dict(
                source=(activation(x) @ weights[i]).bfloat16(),
                gamma=norm[i],
                cos=cos[0, positions],
                sin=sin[0, positions],
                slots=slots,
                cache=target,
            )
        )
    assert torch.equal(cache, expected)
    assert (cache[:, 0, 127] != 165).any()


def test_weight_shards_and_retained_pool_specs():
    """Compare the serving signatures without allocating the checkpoint."""
    import inspect
    from models.deepseek_v4_1_flash_lowlat.decode_fwd_lowlat import decode_fwd_rank

    decode = inspect.get_annotations(decode_fwd_rank._func, eval_str=True)
    prefill = inspect.get_annotations(fwd.l2_prefill_fwd_dspark._func, eval_str=True)
    names = list(prefill)
    weights = names[names.index("target_embedding_weight") : names.index("lm_head_weight") + 1]
    for name in weights + ["draft_main_proj_weight", "draft_main_proj_scale", "draft_main_norm_weight"]:
        if name.endswith("_table"):
            continue
        want, got = decode[name], prefill[name]
        assert got.dtype == want.dtype
        assert [str(d) for d in got.shape] == [str(d) for d in want.shape]
        assert getattr(got, "layout", None) == getattr(want, "layout", None)
    for name in ("draft_wkv", "draft_wkv_scale", "draft_kv_norm_weight"):
        assert list(prefill[name].shape) == [3, *decode[name].shape[1:]]
        assert prefill[name].dtype == decode[name].dtype
    specs = {s.name: s for s in fwd.build_tensor_specs(dspark=True)}
    fwd.validate_prefill_caches(specs, max_seq_len=fwd.CAPACITY, dspark=True)
    assert specs["engram_ids"].shape == [TP_SIZE, 2 * fwd.CAPACITY * 24, 1]
    assert specs["lm_head_weight"].shape == [TP_SIZE, 5120, 129280 // TP_SIZE]
    assert specs["sampled_ids"].shape == [TP_SIZE, 1]
    assert specs["logits"].shape == [TP_SIZE, 16, 129280]
