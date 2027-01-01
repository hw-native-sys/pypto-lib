# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU contracts for single-request pure-TP prefill and retained decode caches."""

import inspect
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


@pytest.fixture(scope="module")
def fwd():
    """Import the serving planner with local annotation support in CPU-only CI."""
    import pypto

    if not getattr(pypto, "__pypto_stub__", False):
        from models.deepseek_v4_1_flash_lowlat import prefill_fwd

        yield prefill_fwd
        return

    import models
    import pypto.language as pl

    class Tensor:
        def __class_getitem__(cls, args):
            shape, dtype, *layout = args
            return SimpleNamespace(shape=shape, dtype=dtype, layout=layout[0] if layout else None)

    class Direction:
        def __class_getitem__(cls, annotation):
            return annotation

    def jit(fn=None, **kwargs):
        if fn is None:
            return jit
        fn._func = fn
        return fn

    jit.host = jit.inline = jit.incore = jit.extern = jit
    distributed = SimpleNamespace(DistributedTensor=Tensor)
    modules = {
        "pypto.language.distributed": distributed,
        "pypto.ir.param_info": SimpleNamespace(block_nz_shape=None),
    }
    language = dict(
        distributed=distributed,
        Tensor=Tensor,
        Array=Tensor,
        InOut=Direction,
        Out=Direction,
        jit=jit,
        system=SimpleNamespace(),
        Level=SimpleNamespace(AIC=1, AIV=2, CORE_GROUP=3),
        constexpr=object(),
        NZ=object(),
        INT16=object(),
        UINT64=object(),
        BOOL=object(),
        Tile=pl.Tensor,
        Mem=SimpleNamespace(Vec=1, Mat=2, Acc=3),
        UINT16=object(),
        TileLayout=SimpleNamespace(col_major=1, row_major=2),
        TileView=SimpleNamespace,
        CompactMode=SimpleNamespace(row_plus_one=1),
    )
    with (
        patch.dict(sys.modules, modules),
        patch.dict(vars(models)),
        patch.dict(vars(pl), language),
        patch.object(pypto.runtime, "pto_isa_include_dir", Path.cwd, create=True),
    ):
        from models.deepseek_v4_1_flash_lowlat import prefill_fwd

        yield prefill_fwd


@pytest.mark.parametrize("chunks", [(16384,), (4096,) * 2, (4096,) * 4, (8192,) * 2, (4095, 4096, 8193)])
def test_chunk_equivalence(fwd, chunks):
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    tokens = (torch.arange(sum(chunks)) * 179 + 27) % fwd.VOCAB
    limit = len(tokens) + fwd.DECODE_SEQ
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
        assert torch.equal(plan["history_tail"], tokens[:end][-3:].flip(0))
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
    handoff = init_decode_handoff_state(tokens, 123, limit, tp_size=8, cache_state=previous)
    assert (handoff["state_meta"][..., 2] == len(tokens)).all()


def test_short_replay_requires_complete_window(fwd):
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    tokens = torch.arange(513)
    limit = len(tokens) + fwd.DECODE_SEQ
    plan = fwd.prepare_prefill_inputs(
        prompt_ids=tokens, capacity=544, replay_lens=[17], dspark=True, max_seq_len=limit
    )
    assert torch.equal(plan["position_ids"][1, :17], tokens[-17:])
    assert torch.equal(plan["replay_rows"][:17], tokens[-17:])
    assert (plan["history_slots"][1] == -1).all()
    assert (plan["draft_context_slots"] >= 0).sum() == 17
    assert (plan["window_indices"][1, 0] >= 0).sum() == 1
    assert plan["logit_rows"].ge(0).sum() == 1
    assert plan["main_slots"][1, -1] == 512
    assert plan["counts"][2:].sum() == 17
    assert plan["window_valid_start"] == 496
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, limit, cache_state=plan)


@pytest.mark.parametrize("replay", [128, 513])
def test_replay_and_handoff(fwd, replay):
    from models.deepseek_v4_1_flash_lowlat import decode_metadata as state
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    tokens = torch.arange(513)
    limit = len(tokens) + fwd.DECODE_SEQ
    plan = fwd.prepare_prefill_inputs(
        prompt_ids=tokens, capacity=544, replay_lens=[replay], dspark=True, max_seq_len=limit
    )
    assert plan["window_valid_start"] == 385
    handoff = init_decode_handoff_state(tokens, 123, limit, cache_state=plan)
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
        name: plan[name].unsqueeze(0).repeat(fwd.TP_SIZE, *([1] * len(shape)))
        for name, shape in shapes.items()
    }
    fwd.validate_prefill_caches(stacked, max_seq_len=limit, dspark=True)
    with pytest.raises(ValueError):
        fwd.validate_prefill_caches(plan, max_seq_len=p * 128 + 1)


@pytest.mark.parametrize("start", [1, 64, 129])
def test_reject_noncontiguous_plan_reuse(fwd, start):
    args = dict(capacity=128, max_seq_len=256)
    prior = fwd.prepare_prefill_inputs(torch.arange(128), **args)
    with pytest.raises(ValueError, match="start_pos"):
        fwd.prepare_prefill_inputs(torch.arange(start, start + 2), start_pos=start, cache_state=prior, **args)


def test_prior_plan_restart_and_continuation(fwd):
    args = dict(capacity=128, max_seq_len=256)
    prior = fwd.prepare_prefill_inputs(torch.arange(128), **args)
    restart = fwd.prepare_prefill_inputs(torch.tensor([42, 43]), start_pos=0, cache_state=prior, **args)
    assert restart["window_valid_end"] == 2
    assert restart["history_tail"].tolist() == [43, 42]
    assert (restart["history_slots"] == -1).all()
    assert restart["c2a_compressed_slots"][:2].tolist() == [-1, 0]

    continued = fwd.prepare_prefill_inputs(torch.arange(128, 130), start_pos=128, cache_state=prior, **args)
    assert continued["window_valid_end"] == 130
    assert torch.equal(continued["history_slots"], torch.arange(1, 128).expand(2, -1))
    assert continued["c2a_compressed_slots"][:2].tolist() == [-1, 64]


def test_restart_resets_target_and_draft_windows(fwd):
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    prior = fwd.prepare_prefill_inputs(torch.arange(128), capacity=128, dspark=True)
    tokens = torch.arange(128, 256)
    args = dict(capacity=128, start_pos=0, cache_state=prior, dspark=True)
    short = fwd.prepare_prefill_inputs(tokens, replay_lens=17, **args)
    assert short["window_valid_start"] == short["draft_window_valid_start"] == 111
    assert (short["history_slots"] == -1).all()
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, cache_state=short)

    full = fwd.prepare_prefill_inputs(tokens, replay_lens=128, **args)
    assert full["window_valid_start"] == full["draft_window_valid_start"] == 0
    assert full["window_valid_end"] == 128
    assert (full["history_slots"] == -1).all()
    init_decode_handoff_state(tokens, 123, cache_state=full)


def test_retained_window_coverage(fwd):
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    tokens = torch.arange(513)
    args = dict(capacity=544, max_seq_len=544, dspark=True)
    retained = fwd.prepare_prefill_inputs(tokens[:496], **args)
    plan = fwd.prepare_prefill_inputs(tokens[496:], start_pos=496, cache_state=retained, **args)
    assert plan["window_valid_start"] == 385
    init_decode_handoff_state(tokens, 123, cache_state=plan)
    restart = fwd.prepare_prefill_inputs(tokens, start_pos=0, replay_lens=17, cache_state=retained, **args)
    assert restart["window_valid_start"] == restart["draft_window_valid_start"] == 496
    assert (restart["history_slots"] == -1).all()
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, cache_state=restart)

    partial = fwd.prepare_prefill_inputs(tokens[:496], replay_lens=110, **args)
    gap = fwd.prepare_prefill_inputs(tokens[496:], start_pos=496, cache_state=partial, **args)
    assert gap["window_valid_start"] == 386
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, cache_state=gap)
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, cache_state=retained)
    target_only = fwd.prepare_prefill_inputs(tokens, capacity=544)
    with pytest.raises(ValueError, match="DSpark"):
        init_decode_handoff_state(tokens, 123, cache_state=target_only)
    target_only["draft_window_cache"] = torch.zeros_like(plan["draft_window_cache"])
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, cache_state=target_only)


def test_external_cache_coverage(fwd):
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    tokens = torch.arange(129)
    args = dict(capacity=128, max_seq_len=256, dspark=True)
    retained = fwd.prepare_prefill_inputs(tokens[:128], **args)
    pools = {name: value for name, value in retained.items() if "cache" in name}
    args.update(cache_state=pools, history_tail=tokens[125:128].flip(0), start_pos=128)
    partial = fwd.prepare_prefill_inputs(tokens[128:], **args)
    with pytest.raises(ValueError, match="complete target and draft"):
        init_decode_handoff_state(tokens, 123, cache_state=partial)
    plan = fwd.prepare_prefill_inputs(tokens[128:], swa_valid_start=1, **args)
    init_decode_handoff_state(tokens, 123, cache_state=plan)
    with pytest.raises(ValueError, match="prefill plan"):
        init_decode_handoff_state(tokens, 123)
    external = init_decode_handoff_state(tokens, 123, window_pages=2, prefix_pages=2)
    assert torch.equal(external["draft_table"][0], plan["draft_table"])


def test_retained_page_mappings(fwd):
    from models.deepseek_v4_1_flash_lowlat.prefill_utils import init_decode_handoff_state

    tokens = torch.arange(132)
    args = dict(capacity=128, max_seq_len=256, dspark=True)
    retained = fwd.prepare_prefill_inputs(tokens[:126], **args)
    reverse = torch.tensor([[1, 0]], dtype=torch.int32)
    for name in (
        "target_window_table",
        "target_c1a_table",
        "c1a_index_block_table",
        "target_c2a_table",
        "c2a_index_block_table",
    ):
        retained[name] = reverse
    retained["draft_table"] = reverse.repeat(3, 1, 1)
    plan = fwd.prepare_prefill_inputs(tokens[126:], start_pos=126, cache_state=retained, **args)
    physical = torch.tensor([254, 255, 0, 1, 2, 3])
    for stage in range(2):
        assert torch.equal(plan["window_slots"][stage, :6], physical)
        assert torch.equal(plan["history_slots"][stage], torch.arange(128, 254))
    assert torch.equal(plan["draft_context_slots"][:6], physical)
    slots = plan["draft_slots"]
    assert torch.equal(slots[slots >= 0].sort().values, physical.sort().values)
    assert torch.equal(plan["c1a_compressed_slots"][:6], physical)
    assert torch.equal(plan["c2a_compressed_slots"][:6], torch.tensor([-1, 127, -1, 0, -1, 1]))
    assert torch.equal(plan["main_slots"][0, :66], torch.cat((torch.arange(64, 128), torch.arange(2))))
    assert torch.equal(plan["main_slots"][1], torch.cat((torch.arange(128, 256), torch.arange(4))))
    handoff = init_decode_handoff_state(tokens, 123, cache_state=plan)
    for name in (
        "target_window_table",
        "target_c1a_table",
        "c1a_index_block_table",
        "target_c2a_table",
        "c2a_index_block_table",
        "draft_table",
        "state_block_table",
    ):
        assert torch.equal(plan[name], retained[name])
        assert torch.equal(handoff[name], retained[name].expand_as(handoff[name]))


@pytest.mark.parametrize(
    "name",
    [
        "c1a_index_block_table",
        "c2a_index_block_table",
        "draft_table",
        "target_window_table",
        "state_block_table",
    ],
)
def test_reject_conflicting_page_mappings(fwd, name):
    retained = fwd.prepare_prefill_inputs(torch.arange(64), max_seq_len=256, dspark=True)
    invalid = retained[name].clone()
    if name == "draft_table":
        invalid[1] = invalid[1].flip(-1)
    elif name.endswith("index_block_table"):
        invalid = invalid.flip(-1)
    else:
        invalid[0, 0] = 1
    retained[name] = invalid
    with pytest.raises(ValueError, match=name):
        fwd.prepare_prefill_inputs(
            torch.arange(64, 66), start_pos=64, max_seq_len=256, dspark=True, cache_state=retained
        )


def test_distinct_window_and_draft_mappings(fwd):
    table = torch.tensor([[1, 0]], dtype=torch.int32)
    retained = fwd.prepare_prefill_inputs(torch.arange(64), window_block_table=table, dspark=True)
    args = dict(start_pos=64, cache_state=retained, dspark=True)
    plan = fwd.prepare_prefill_inputs(torch.arange(64, 66), **args)
    assert plan["window_slots"][1, :2].tolist() == [192, 193]
    assert plan["draft_context_slots"][:2].tolist() == [64, 65]
    with pytest.raises(ValueError, match="remap"):
        fwd.prepare_prefill_inputs(torch.arange(64, 66), window_block_table=table.flip(-1), **args)


def test_invalid_position_range(fwd):
    with pytest.raises(ValueError, match="sequence range"):
        fwd.prepare_prefill_inputs(
            torch.arange(33), capacity=64, start_pos=fwd.FLASH.max_position_embeddings - 32
        )


def test_weight_shards_and_retained_pool_specs(fwd):
    """Compare the serving signatures without allocating the checkpoint."""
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
    assert specs["engram_ids"].shape == [fwd.TP_SIZE, 2 * fwd.CAPACITY * 24, 1]
    assert specs["lm_head_weight"].shape == [fwd.TP_SIZE, 5120, 129280 // fwd.TP_SIZE]
    assert specs["sampled_ids"].shape == [fwd.TP_SIZE, 1]
    assert specs["logits"].shape == [fwd.TP_SIZE, 16, 129280]
