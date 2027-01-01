# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verify each replicated request transition and compare accepted streams across draft widths."""

import torch

from .scenario import ACCEPT, DRAFT_TOKENS, TP, WIDTH


def reference_prefix(tokens, limit, eos):
    """Require the requested length unless a real EOS appears first."""
    if limit < 1:
        raise ValueError("Choose at least one reference token")
    stops = set(eos if isinstance(eos, list) else [eos])
    for i, token in enumerate(tokens[:limit]):
        if token in stops:
            return tokens[:i + 1]
    if len(tokens) < limit:
        raise ValueError(f"Serving trace has only {len(tokens)} accepted tokens for a {limit}-token comparison")
    return tokens[:limit]


def compare_tokens(tokens, expected):
    """The reference and lowlat decoder can accept different prefix lengths per step."""
    mismatch = next((i for i, (a, b) in enumerate(zip(tokens, expected)) if a != b), None)
    return {
        "passed": mismatch is None and len(tokens) >= len(expected), "required": len(expected),
        "matched": min(len(tokens), len(expected)) if mismatch is None else mismatch,
        "first_mismatch": mismatch,
    }


def verify_step(outputs, *, anchor, generation, limit, previous, width, vocab, greedy, accept=ACCEPT, eos_token_id=None):
    """Check the live prefix on every rank, including the proposal consumed by the next step."""
    accepted = verify_feedback(
        outputs, anchor=anchor, previous_drafts=previous[1:], width=width, vocab=vocab,
        accept=accept, eos_token_id=eos_token_id,
    )
    verify_state(
        outputs, anchor=anchor, generation=generation, limit=limit, accepted=accepted,
        vocab=vocab, greedy=greedy, eos_token_id=eos_token_id if accept is None else None,
    )
    return accepted


def verify_feedback(outputs, *, anchor, previous_drafts, width, vocab, accept=ACCEPT, eos_token_id=None):
    """Check the values returned by the chip into this dispatch's output slot."""
    counts = outputs["accepted_counts"].flatten()
    count = int(counts[0])
    count_ok = (1 <= count <= width) if accept is None else (count == min(width, accept))
    if counts.numel() != TP or width not in (1, WIDTH) or not count_ok or not counts.eq(count).all():
        raise ValueError(f"Invalid or divergent acceptance at position {anchor}: {counts.tolist()}")
    live = outputs["accepted_ids"][:, 0, :count]
    if not live.eq(live[:1]).all() or live.min() < 0 or live.max() >= vocab:
        raise ValueError(f"Invalid or divergent accepted IDs at position {anchor}")
    if not live[0, :-1].eq(previous_drafts[:count - 1]).all():
        raise ValueError("Accepted prefix disagrees with the previous draft")
    stopped = accept is None and eos_token_id is not None and int(live[0, -1]) == int(eos_token_id)
    drafts = outputs["draft_ids"][:, 0]
    conf = outputs["confidences"][:, 0]
    if tuple(drafts.shape) != (TP, DRAFT_TOKENS) or conf.shape != drafts.shape:
        raise ValueError("Expected seven drafts per TP rank")
    checks = {
        "active width": outputs["active_widths"].eq(width),
        "last sampled token": outputs["last_sampled"].flatten().eq(live[:, -1]),
    }
    if stopped:
        checks["commit"] = outputs["committed"].eq(0) | outputs["committed"].eq(1)
    else:
        checks.update({
            "commit": outputs["committed"].eq(1),
            "draft range": (drafts >= 0) & (drafts < vocab),
            "replicated drafts": drafts.eq(drafts[:1]),
            "confidence range": (conf >= 0) & (conf <= 1),
            "replicated confidences": torch.isclose(conf, conf[:1], rtol=1e-4, atol=1e-6),
        })
    for name, valid in checks.items():
        if not valid.all():
            raise ValueError(f"Invalid {name} at position {anchor}")
    return live[0].tolist()


def verify_state(outputs, *, anchor, generation, limit, accepted, vocab, greedy, eos_token_id=None):
    """Read recurrent state only at a boundary where no successor can overwrite it."""
    meta = outputs["state_meta"][:, 0]
    state = outputs["state_tokens"][:, 0]
    drafts = outputs["draft_ids"][:, 0]
    new = anchor + len(accepted)
    stopped = eos_token_id is not None and int(accepted[-1]) == int(eos_token_id)
    expected_valid = 0 if stopped else 1
    expected_drafts = 0 if (stopped or new + DRAFT_TOKENS >= limit) else DRAFT_TOKENS
    header = meta.new_tensor([expected_valid, generation, new, new, expected_drafts, limit])
    if not meta[:, :6].eq(header).all():
        raise ValueError(f"Invalid request position, generation or capacity at position {anchor}")
    if tuple(state.shape) != (TP, WIDTH) or not state[:, 0].eq(accepted[-1]).all():
        raise ValueError(f"Invalid next anchor token at position {anchor}")
    if expected_drafts == 0:
        return
    if not state[:, 1:].eq(drafts).all():
        raise ValueError(f"Invalid saved draft tokens at position {anchor}")
    if meta.shape[-1] > 16:
        probs = meta[:, 16:].view(torch.float32).reshape(len(meta), DRAFT_TOKENS, vocab)
        sums = probs.sum(-1)
        if not (probs >= 0).all() or not torch.allclose(sums, torch.ones_like(sums), rtol=1e-4, atol=0):
            raise ValueError("Invalid stored draft distribution")
        torch.testing.assert_close(probs, probs[:1].expand_as(probs), rtol=1e-4, atol=1e-6)
        if greedy and not probs.gather(-1, drafts.long().unsqueeze(-1)).eq(1).all():
            raise ValueError("Greedy proposal distribution disagrees with the published draft IDs")
