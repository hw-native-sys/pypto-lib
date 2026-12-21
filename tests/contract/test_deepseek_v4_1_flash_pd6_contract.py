# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check the A5 serving boundary in a fresh model specialization."""

import ast
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/deepseek_v4_1_flash_pd6"
ADAPTER = ROOT / ".github/scripts/deepseek-v4-flash-pd6-vllm-kernel"


def test_pd6_serving_contract():
    # Other models also import top-level modules named config and decode_fwd.
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", ASCEND_RT_VISIBLE_DEVICES="-1")
    subprocess.run([sys.executable, "-B", __file__], cwd=ROOT, env=env, check=True, timeout=180)


if __name__ == "__main__":
    sys.path[:0] = [str(ADAPTER), str(MODEL), str(ROOT)]
    from prepare_v41 import specialize

    class PD6Contract(unittest.TestCase):
        def check_inputs(self, names):
            for layer in (2, 8, 14, 20):
                self.assertIn(f"native_raw_{layer}", names)
                self.assertIn(f"native_history_{layer}", names)
            required = {
                "slot_ids", "generations", "c1a_index_block_table", "c2a_index_block_table",
                "native_c1a_lookup", "native_complete", "sample_logits_buf", "target_hidden_padded",
                "accepted_counts", "accepted_ids",
            }
            self.assertFalse(required - names)
            self.assertNotIn("forced_accept_counts", names)
            self.assertFalse(any(name.startswith("engram_") for name in names))

        def test_source_signature(self):
            # The generic CPU job has Torch but no PyPTO compiler.
            tree = ast.parse((MODEL / "decode_fwd_dspark.py").read_text(encoding="utf-8"))
            entry, = [
                node for node in tree.body
                if isinstance(node, ast.FunctionDef) and node.name == "l2_decode_fwd_dspark_kernel"
            ]
            self.check_inputs({param.arg for param in entry.args.args})

        @unittest.skipUnless(find_spec("pypto"), "Graph specialization requires PyPTO")
        def test_decode_inputs_and_outputs(self):
            model = specialize("native_w13")
            self.check_inputs(set(model.l2_decode_fwd_dspark_kernel.param_names))
            self.assertEqual(model.ROWS, 6)
            self.assertEqual(model.DECODE_BATCH, 10)
            self.assertEqual(model.draft.STATE_DRAFT_WRITE_START, 9)
            self.assertTrue(callable(model.engram_projection_codegen))

        @unittest.skipUnless(find_spec("pypto"), "KV quantization imports PyPTO")
        def test_compressed_rows_do_not_modify_borrowed_pages(self):
            import torch
            specialize("native_w13")
            from v41_kv import pack_rows

            native = torch.full((1, 320), 17, dtype=torch.uint8)
            scales = native[:, 256:].view(torch.bfloat16)
            scales.fill_(1)
            packed, changed = pack_rows(native, compressed=True)
            self.assertEqual(changed, 0)
            self.assertEqual(packed.shape, (1, 288))
            scales[0, 0] = 1.0625
            original = native.clone()
            with self.assertRaisesRegex(ValueError, "require requantization"):
                pack_rows(native, compressed=True)
            converted, changed = pack_rows(native, compressed=True, allow_requantize=True)
            self.assertEqual(changed, 1)
            self.assertTrue(torch.equal(converted[:, 8:256], packed[:, 8:256]))
            self.assertTrue(torch.equal(native, original))

        def test_acceptance_ignores_stale_rows(self):
            from v41_state import accepted_tokens

            self.assertEqual(accepted_tokens(1, [7, -1, -1]), [7])
            self.assertEqual(accepted_tokens(6, list(range(6))), list(range(6)))
            for count in (0, 7):
                with self.assertRaises(ValueError):
                    accepted_tokens(count, list(range(7)))

    unittest.main()
