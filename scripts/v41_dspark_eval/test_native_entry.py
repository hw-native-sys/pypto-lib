# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the compatibility layer independently of the current PyPTO checkout."""

import ast
from pathlib import Path
import unittest

from scripts.v41_dspark_eval.native_entry import specialize


MODEL = b"""
def l2_decode_fwd_dspark(markov_confidence_weight, target_fwd_moe_workspace):
    dspark_query(slot_ids, slot_ids, use_eplb=False)
    decode_fwd(slot_ids, slot_ids, limit, use_eplb=False)
    decode_accept(slot_ids, use_accept_control=False)

def l3_decode_fwd_dspark(markov_confidence_weight: pl.Array[N, pl.Tensor[[D], pl.BF16]],
                         ids: pl.Out[pl.Array[N, pl.Tensor[[B], pl.INT32]]]):
    uniform_active = active
    if uniform_active:
        with pld.spmd(N):
            l2_decode_fwd_dspark(markov_confidence_weight[rank], target_fwd_moe_workspace)
    else:
        fallback()
"""


class TestNativeEntry(unittest.TestCase):
    def source(self, controlled, model=MODEL):
        wrapper = Path(__file__).with_name("entries.py").read_bytes()
        data = specialize(model, wrapper, {"ids"}, uniform_counts=controlled)
        compile(data, "capacity_entry.py", "exec")
        return ast.unparse(ast.parse(data))

    def test_native_preserves_real_routing(self):
        text = self.source(False)
        self.assertIn("use_eplb=False", text)
        self.assertIn("use_accept_control=False", text)
        self.assertIn("fallback()", text)
        self.assertNotIn("forced_accept_counts", text)
        self.assertIn("ids: pl.Out[pl.Tensor[[N, B], pl.INT32]]", text)

    def test_uniform_uses_the_model_launch_and_explicit_counts(self):
        text = self.source(True)
        self.assertIn("decode_accept(forced_accept_counts, use_accept_control=ACCEPT_CONTROL_ENABLED)", text)
        self.assertIn("dspark_query(draft_eplb_l2p, draft_eplb_rc, use_eplb=EPLB_ENABLED)", text)
        self.assertIn("decode_fwd(eplb_l2p, eplb_rc, limit, use_eplb=EPLB_ENABLED)", text)
        self.assertNotIn("fallback()", text)
        self.assertIn("forced_accept_counts[rank], target_fwd_moe_workspace", text)
        self.assertIn("with pld.spmd(N)", text)

    def test_accuracy_adds_six_snapshots_without_forced_routing(self):
        state = ["state_tokens", "state_meta", "mtp_token_ids_pool", "mtp_confidence_pool",
                 "mtp_logprobs_index_pool", "mtp_logprobs_pool"]
        model = MODEL.replace(b"target_fwd_moe_workspace):",
                              ("target_fwd_moe_workspace, " + ", ".join(state) + ", rank):").encode())
        model = model.replace(b"target_fwd_moe_workspace)",
                              ("target_fwd_moe_workspace, " + ", ".join(state) + ", rank)").encode())
        wrapper = Path(__file__).with_name("entries.py").read_bytes()
        text = specialize(model, wrapper, {"ids"}, uniform_counts=False, capture_state=True).decode()
        self.assertNotIn("forced_accept_counts", text)
        self.assertIn("src = (slot + 1) * DSPARK_QUERY_WIDTH + j", text)
        for name in state:
            self.assertIn(f"post_{name}[rank]", text)
        with self.assertRaisesRegex(ValueError, "natural acceptance"):
            specialize(model, wrapper, {"ids"}, uniform_counts=True, capture_state=True)
        with self.assertRaisesRegex(ValueError, "state parameters"):
            specialize(MODEL, wrapper, {"ids"}, uniform_counts=False, capture_state=True)

    def test_disabled_mapping_matrix_only(self):
        model = MODEL.replace(b"    dspark_query(",
                              b"    unused_l2p = pl.reshape(slot_ids, [DECODE_BATCH, 1])\n    dspark_query(")
        model = model.replace(b"slot_ids, slot_ids,", b"unused_l2p, slot_ids,")
        self.assertIn("unused_l2p = pl.reshape", self.source(False, model))
        self.assertEqual(self.source(True, model), self.source(True))
        for old, new in ((b"DECODE_BATCH, 1", b"1, DECODE_BATCH"),
                         (b"decode_accept(slot_ids", b"decode_accept(unused_l2p"),
                         (b"decode_fwd(unused_l2p", b"decode_fwd(slot_ids")):
            with self.assertRaises(ValueError):
                self.source(True, model.replace(old, new))

    def test_reject_changed_dummy_input(self):
        with self.assertRaisesRegex(ValueError, "control point"):
            self.source(True, MODEL.replace(b"decode_accept(slot_ids", b"decode_accept(proposals"))
