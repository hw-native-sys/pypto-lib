# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check reference alignment, NZ logits and privacy of the CPU diagnostic report."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from scripts.v41_dspark_eval.data_io import DEVICE_STATE_NAMES
from scripts.v41_lowlat_eval import diagnose


class DiagnosticTest(unittest.TestCase):
    def test_hidden_and_logits(self):
        ref = torch.arange(1, 49).bfloat16()
        metrics = diagnose._hidden_metrics(ref * 2, ref)
        self.assertAlmostEqual(metrics["cosine"], 1.0)
        self.assertEqual(metrics["relative_l2"], 1.0)
        self.assertEqual(len(metrics["slices"]), 3)
        with self.assertRaises(ValueError):
            diagnose._hidden_metrics(ref * 0, ref)

        generator = torch.Generator().manual_seed(99)
        inputs = torch.randn(4, 32, generator=generator).bfloat16()
        weight = torch.randn(2, 32, 48, generator=generator).bfloat16()
        packed = weight.view(2, 2, 16, 3, 16).permute(0, 3, 1, 2, 4).contiguous().view_as(weight)
        full = torch.cat(list(weight), dim=1)
        expected = (inputs.float() @ full.float()).bfloat16().float()
        torch.testing.assert_close(diagnose._lm_logits(inputs, packed), expected, rtol=0, atol=0)

    def test_ties(self):
        scores = torch.tensor([2., 4., 4., 0.])
        result = diagnose._margin(scores, 2, 0)
        self.assertEqual(result["selected_rank"], 1)
        self.assertEqual(result["reference_rank"], 3)
        self.assertEqual(result["reference_gap"], 2)
        self.assertEqual(result["top_gap"], 0)
        self.assertEqual(result["top_ties"], 2)
        self.assertFalse(result["cpu_greedy_agrees"])
        self.assertTrue(diagnose._margin(scores, 1, 2)["cpu_greedy_agrees"])
        with self.assertRaises(ValueError):
            diagnose._margin(scores, -1, 1)

    def setUp(self):
        keys = dict(snapshot_id="snapshot", rank=1, request=0)
        case = dict(**keys, anchor=30, model_source_identity="src", engram_hash_identity="hash")
        self.plan = dict(
            format="v41_lowlat_plan_v1", tp=8, mode="real", model_revision="version", engram_storage="device",
            checkpoint="ckpt", weights_dir="pack", checkpoint_identity="ck", weight_id="pack-id", build_id="build",
        )
        self.record = dict(
            **self.plan, **case, case_index=0, stage="accuracy", temperature=0.0,
            prompt_tokens=29, accepted_counts=[1, 3], accuracy={"first_mismatch": 2},
        )
        self.record["format"] = "v41_lowlat_v1"
        self.plan["cases"] = [case]
        self.capture = dict(
            **keys, case_index=0, first_hidden=torch.ones(48, dtype=torch.bfloat16), offset=2,
            x_hc=torch.ones(4, 16), pre_mix=torch.ones(4), selected_id=0, reference_id=7,
        )

    def test_inconsistent_artifacts(self):
        for field in ("case_index", "snapshot_id", "rank", "request", "offset"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                diagnose._check_case(self.plan, self.record, {**self.capture, field: -1})
        for field in ("build_id", "weight_id", "checkpoint_identity", "engram_hash_identity"):
            with self.subTest(field=field), self.assertRaises(ValueError):
                diagnose._check_case(self.plan, {**self.record, field: "changed"}, self.capture)

    def test_reordered_serving_rows(self):
        # The selected slot moves to request row one, then back to row zero.
        manifest = dict(
            snapshot_id="snapshot", world_size=8, engram_hash_identity="hash", verify_steps=2,
            pool_geometry={"requests_per_rank": 2, "prompt_tokens": 29},
            dump_config={"checkpoint_identity": "ck", "model_source_identity": "src"},
        )
        state = {"state_meta": torch.zeros(8, 2, 16, dtype=torch.int32)}
        state["state_meta"][1, 1, :4] = torch.tensor([1, 3, 30, 30])
        host = {"slot_ids": torch.tensor([[1, 0]] * 8), "generations": torch.tensor([[3, 2]] * 8)}
        trace = dict(snapshot_id="snapshot", engram_hash_identity="hash", verify_steps=2, steps=[])
        for i in range(2):
            data = {name: value.flip(1) if i == 0 else value for name, value in host.items()}
            out = {"accepted_counts": torch.ones(8, 2).int(), "accepted_ids": torch.zeros(8, 2, 4).int()}
            out["accepted_counts"][1, 1 - i] = 2
            out["accepted_ids"][1, 1 - i, :2] = torch.tensor([7, 3])
            trace["steps"].append(dict(step=i, inputs=data, outputs=out, post_state=dict.fromkeys(DEVICE_STATE_NAMES)))
        hidden = torch.zeros(8, 8, 48, dtype=torch.bfloat16)
        hidden[1, 4] = 1
        trace["steps"][0]["outputs"].update(target_hidden_padded=hidden, draft_head_hidden=None)
        head = torch.zeros(8, 16, 16, dtype=torch.bfloat16)
        head[0, :, 0] = 1
        pack = SimpleNamespace(identity="pack-id", tensor={
            "final_norm_weight": torch.ones(8, 16), "lm_head_weight": head,
        }.__getitem__)
        hc = SimpleNamespace(golden_hc_head_norm=lambda x, mix, norm: x[:, 0] * norm)
        with (TemporaryDirectory() as directory,
              patch.object(diagnose.program, "load_entry", return_value=SimpleNamespace(build_tensor_specs=list)),
              patch.object(diagnose, "WeightPack", return_value=pack),
              patch.dict(sys.modules, {"models.deepseek_v4_1_flash_lowlat.hc": hc}),
              patch("scripts.v41_dspark_eval.data_io.checkpoint_identity", return_value="ck")):
            p = Path(directory)
            torch.save(host, p / "host_meta.pt")
            torch.save(state, p / "dspark_state.pt")
            torch.save(trace, p / "reference_trace.pt")
            torch.save([self.capture], p / "diagnostics.pt")
            for name, payload in (("manifest", manifest), ("plan", self.plan), ("results", [self.record])):
                (p / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")
            with patch("builtins.print"):
                diagnose.diagnose(p, p, [p])
            text = (p / "diagnostics.json").read_text(encoding="utf-8")
            row = json.loads(text)["cases"][0]
            self.assertEqual(row["first_hidden"]["relative_l2"], 0)
            self.assertEqual(row["logits"]["reference_rank"], 2)
            self.assertTrue(row["logits"]["cpu_greedy_agrees"])
            for key in ("selected_id", "reference_id", "snapshot_id", "x_hc"):
                self.assertNotIn(key, text)
            self.assertIn("CPU reconstruction", (p / "diagnostics.md").read_text(encoding="utf-8"))
            clean = dict(offset=None, first_hidden=hidden[1, 4])
            self.assertTrue(torch.equal(
                diagnose._reference_row(self.record, clean, manifest, state, host, trace),
                clean["first_hidden"],
            ))
            with self.assertRaisesRegex(ValueError, "reference stream"):
                diagnose._reference_row(self.record, {**self.capture, "reference_id": 6}, manifest, state, host, trace)


if __name__ == "__main__":
    unittest.main()
