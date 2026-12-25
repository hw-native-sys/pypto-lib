# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compare packed prompt execution and graph replay with isolated cache owners."""
import argparse

import torch

from models.qwen3_8_27b_2.model import Model


def check_group(model, lengths, owners, generator):
    # Reverse the page pool so indexing by logical position cannot pass by accident.
    model.table.copy_(model.table.flatten().flip(0).reshape_as(model.table))
    for owner in owners:
        model.clear(*model.caches[:2], owner)
    chunks = []
    for i, (length, owner) in enumerate(zip(lengths, owners, strict=True)):
        start = i + 1
        ids = torch.randint(0, 32000, (start + length,), generator=generator, dtype=torch.int32)
        model.extend_slot(ids[:start], 0, owner, emit_last=False)
        chunks.append((ids[start:], start, owner, i != 1))
    initial = model.snapshot()
    selected = []
    for tokens, start, owner, emit in chunks:
        value = model.extend_slot(tokens, start, owner, emit_last=emit)
        if emit:
            selected.append(value)
    expected = torch.cat(selected)
    _, caches = model.snapshot()
    # Exercise eager registration, capture and replay with the same shape.
    for greedy in (False, False, False, True):
        model.restore(initial)
        result = model.prefill_packed(chunks, greedy=greedy)
        torch.testing.assert_close(result, expected.argmax(1).int() if greedy else expected, rtol=0, atol=0)
        for actual, reference in zip(model.snapshot()[1], caches, strict=True):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    print(f"Matched isolated logits, greedy choices and resident state for prompt lengths {lengths}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--device", type=int, default=0)
    args = parser.parse_args()
    generator = torch.Generator().manual_seed(151)
    model = Model(args.model, 256, device=args.device, slots=5, page_size=32, graph=True, prefill_graph=True)
    try:
        # Keep one inactive owner. Use different owner orders at identical segment lengths.
        for lengths in ((33, 17, 7, 45), (64, 64, 64, 64), (65, 83, 96, 127), (130, 172, 129, 188)):
            check_group(model, lengths, (2, 0, 4, 1), generator)
            check_group(model, lengths, (1, 4, 2, 3), generator)
    finally:
        model.close()


if __name__ == "__main__":
    main()
