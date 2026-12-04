# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Single-request greedy acceptance and absolute-position drafter metadata."""

from dataclasses import dataclass
from config import DSPARK as S, BLOCK_SIZE




@dataclass(frozen=True)
class Acceptance:
    matched_drafts: int
    committed_rows: int
    emitted_ids: tuple[int, ...]
    anchor_position: int
    anchor_id: int
    finished: bool


def accept(anchor_position, drafts, target_ids, *, remaining, eos_ids=()):
    """Commit the old anchor and matched drafts; emit the matching prefix and bonus."""
    if anchor_position < 0 or remaining <= 0:
        raise ValueError("acceptance requires a valid anchor and positive output budget")
    if len(drafts) not in (0, S.query_rows) or len(target_ids) != len(drafts) + 1:
        raise ValueError("verification requires one anchor row plus zero or five draft rows")
    matched = 0
    while matched < len(drafts) and drafts[matched] == target_ids[matched]:
        matched += 1
    proposed = tuple(int(token) for token in drafts[:matched]) + (int(target_ids[matched]),)
    emitted = proposed[:remaining]
    for index, token in enumerate(emitted):
        if token in eos_ids:
            emitted = emitted[:index + 1]
            break
    finished = len(emitted) == remaining or emitted[-1] in eos_ids
    # The final emitted token remains pending, including EOS and length-limited exits.
    committed = len(emitted)
    return Acceptance(matched, committed, emitted, anchor_position + committed, emitted[-1], finished)


def use_drafter(anchor_position, *, remaining, context_capacity):
    return remaining >= S.verify_rows and anchor_position + S.verify_rows <= context_capacity


def draft_metadata(anchor_position):
    """Map the last 128 context rows and five noncausal query rows to three cyclic pages."""
    import torch

    if anchor_position < 0:
        raise ValueError("anchor position must be non-negative")
    first = max(0, anchor_position - S.context_rows)
    positions = torch.arange(first, anchor_position + S.query_rows, dtype=torch.int64)
    physical = (positions // BLOCK_SIZE % S.context_pages) * BLOCK_SIZE + positions % BLOCK_SIZE
    indices = torch.full((S.query_rows, S.attention_indices), -1, dtype=torch.int32)
    indices[:, :positions.numel()] = physical.to(torch.int32)
    query_positions = torch.arange(anchor_position, anchor_position + S.query_rows, dtype=torch.int32)
    return query_positions, physical[-S.query_rows:], indices


def context_slots(positions):
    return (positions // BLOCK_SIZE % S.context_pages) * BLOCK_SIZE + positions % BLOCK_SIZE


def validate():
    import torch
    from config import STATE_CAPACITY

    cases = 0
    drafts = (10, 11, 12, 13, 14)
    for position in (0, 1, 6, 7, 8, 100, 101, 127, 128, 129, 255, 256, 257, 16384, 16385):
        for matched in range(6):
            target = list(drafts) + [99]
            if matched < 5:
                target[matched] = 99
            result = accept(position, drafts, target, remaining=10)
            if result.emitted_ids != drafts[:matched] + (99,) or result.committed_rows != matched + 1:
                raise RuntimeError("incorrect accepted token prefix")
            if result.anchor_position != position + matched + 1 or result.anchor_id != 99:
                raise RuntimeError("incorrect pending anchor")
            # Simulate candidate writes, then the odd-start predecessor read in the next invocation.
            ring = {p % STATE_CAPACITY: p for p in range(max(0, position - 8), position + 6)}
            if result.anchor_position % 2 and ring[(result.anchor_position - 1) % STATE_CAPACITY] != result.anchor_position - 1:
                raise RuntimeError("verification overwrote the accepted C2A predecessor")
            for budget in range(1, 7):
                tail = accept(position, drafts, target, remaining=budget)
                if tail.emitted_ids != result.emitted_ids[:budget] or tail.committed_rows != len(tail.emitted_ids):
                    raise RuntimeError("incorrect length-limited commit")
            for token in result.emitted_ids:
                stopped = accept(position, drafts, target, remaining=10, eos_ids=(token,))
                if not stopped.finished or stopped.emitted_ids[-1] != token:
                    raise RuntimeError("EOS did not terminate at its first occurrence")
            cases += 1
        _, slots, indices = draft_metadata(position)
        expected = min(position, 128) + 5
        valid = indices[0][indices[0] >= 0]
        if valid.unique().numel() != expected or not torch.equal(valid[-5:].long(), slots):
            raise RuntimeError("drafter page aliases or missing query keys")
        if not bool((indices == indices[0]).all()):
            raise RuntimeError("drafter query rows must share the noncausal key set")
    print(f"DSPARK_STATE_PASS acceptance_cases={cases}")












if __name__ == "__main__":
    validate()
