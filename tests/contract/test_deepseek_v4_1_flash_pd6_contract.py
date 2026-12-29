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
import inspect
import json
from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "models/deepseek_v4_1_flash_pd6"
ADAPTER = ROOT / ".github/scripts/deepseek-v4-flash-pd6-vllm-kernel"


def test_ep_chip_calendar_keys():
    for module, entry, key in (
        ("decode_moe", "l2_megamoe", "local_num_tokens"),
        ("dspark_drafter", "_dspark_prefill_context_kv_rank", "active_tokens"),
        ("mega_moe", "local_compute_test", "0"),
    ):
        tree = ast.parse((MODEL / f"{module}.py").read_text(encoding="utf-8"))
        chip = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == entry)
        calls = [
            node.value for node in chip.body if isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call) and ast.unparse(node.value.func) == "pl.system.set_outer_calendar_hash"
        ]
        assert [ast.unparse(call) for call in calls] == [f"pl.system.set_outer_calendar_hash({key})"], entry


def test_pd6_serving_contract():
    # Other models also import top-level modules named config and decode_fwd.
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", ASCEND_RT_VISIBLE_DEVICES="-1")
    for width, batch in (("3", "8"), ("5", "8"), ("5", "10")):
        env.update(PYPTO_V41_DSPARK_K=width, PYPTO_V41_DECODE_BATCH=batch)
        subprocess.run([sys.executable, "-B", __file__], cwd=ROOT, env=env, check=True, timeout=180)


if __name__ == "__main__":
    sys.path[:0] = [str(ADAPTER), str(MODEL), str(ROOT)]
    from unittest.mock import patch

    from pd6_geometry import serving_geometry
    from prepare_v41 import specialize

    WIDTH = int(os.environ.get("PYPTO_V41_DSPARK_K", "5"))
    BATCH = int(os.environ.get("PYPTO_V41_DECODE_BATCH", "8" if WIDTH == 3 else "10"))
    ROWS = WIDTH + 1

    class PD6Contract(unittest.TestCase):
        @unittest.skipUnless(find_spec("pypto"), "Standalone MoE imports PyPTO")
        def test_standalone_rejects_replica_routing(self):
            for args, enabled in ((["--eplb", "--logical-experts", "8"], "0"), ([], "1")):
                result = subprocess.run(
                    [sys.executable, "-B", str(MODEL / "decode_moe.py"), "--compile-only", *args],
                    env=dict(os.environ, PYPTO_V41_EPLB=enabled),
                    cwd=ROOT, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 2, result.stderr)
                self.assertIn("standalone PD6 decode_moe does not route EPLB replicas", result.stderr)

        @unittest.skipUnless(find_spec("pypto"), "Shared V4.1 helpers require PyPTO")
        def test_shared_kernel_helpers(self):
            import input_pack
            import kernel_source
            import utils
            from models.deepseek_v4_1_flash import input_pack as shared_pack
            from models.deepseek_v4_1_flash.kernel_source import materialize_kernel_source

            self.assertIs(input_pack.standalone_window_writers, shared_pack.standalone_window_writers)
            self.assertIs(kernel_source.materialize_kernel_source, materialize_kernel_source)
            self.assertIs(utils.materialize_kernel_source, materialize_kernel_source)

        @unittest.skipUnless(find_spec("pypto"), "HOST tensor annotations require PyPTO")
        def test_stacked_host_weights(self):
            import decode_moe
            from models.deepseek_v4_1_flash import lm_head
            import mega_moe
            import pypto.language as pl

            cases = (
                (decode_moe.l3_megamoe, decode_moe.build_moe_specs(initialize=False, lazy_hc=True)),
                (lm_head.l3_lm_head, lm_head.build_tensor_specs()),
                (mega_moe.distributed_compute_test, mega_moe.build_distributed_tensor_specs()),
            )
            for entry, specs in cases:
                params = inspect.signature(entry._func).parameters
                stacked = [spec for spec in specs if getattr(spec, "resident", None) == "stacked"]
                self.assertTrue(stacked, entry.__name__)
                for spec in stacked:
                    with self.subTest(entry=entry.__name__, weight=spec.name):
                        annotation = params[spec.name].annotation
                        self.assertIsInstance(annotation, pl.Array)
                        self.assertIsInstance(annotation.dtype, pl.Tensor)
                        self.assertEqual(annotation.extent, spec.shape[0])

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

        def test_profile_selection(self):
            with patch.dict(os.environ):
                os.environ.pop("PYPTO_V41_DECODE_BATCH", None)
                os.environ.pop("PYPTO_V41_DSPARK_K", None)
                self.assertEqual(serving_geometry(), (5, 10))
                os.environ["PYPTO_V41_DSPARK_K"] = "4"
                with self.assertRaisesRegex(ValueError, "must be 3 or 5"):
                    serving_geometry()
                os.environ["PYPTO_V41_DSPARK_K"] = str(WIDTH)
                self.assertEqual(serving_geometry(), (WIDTH, 8 if WIDTH == 3 else 10))
                os.environ["PYPTO_V41_DECODE_BATCH"] = "10" if WIDTH == 3 else "9"
                with self.assertRaisesRegex(ValueError, "requires"):
                    specialize("native_w13")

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
            self.assertEqual(model.ROWS, ROWS)
            self.assertEqual(model.DECODE_BATCH, BATCH)
            params = inspect.signature(model.l2_decode_fwd_dspark_kernel._func).parameters
            self.assertEqual(tuple(params["accepted_ids"].annotation.shape), (BATCH, ROWS))
            self.assertEqual(tuple(params["accepted_counts"].annotation.shape), (BATCH,))
            self.assertEqual(params["draft_ids"].annotation.shape[-1], WIDTH)
            padded = (BATCH * ROWS + 15) // 16 * 16
            for name in ("target_hidden_padded", "sample_logits_buf"):
                self.assertEqual(params[name].annotation.shape[0], padded)
            if WIDTH == 5:
                with patch.dict(os.environ, PYPTO_V41_DECODE_BATCH="10" if BATCH == 8 else "8"):
                    with self.assertRaisesRegex(ValueError, "fresh process"):
                        specialize("native_w13")
            with patch.dict(os.environ, PYPTO_V41_DSPARK_K="5" if WIDTH == 3 else "3",
                            PYPTO_V41_DECODE_BATCH="10" if WIDTH == 3 else "8"):
                with self.assertRaisesRegex(ValueError, "fresh process"):
                    specialize("native_w13")
            self.assertEqual(model.draft.STATE_DRAFT_WRITE_START, 9)
            self.assertTrue(callable(model.engram_projection_codegen))

        @unittest.skipUnless(find_spec("pypto"), "Kernel restore imports PyPTO")
        def test_wrong_compiled_profile_rejected(self):
            from types import SimpleNamespace
            from dspark_kernel import _validate_native_w13
            from pypto.pypto_core import DataType
            from pypto.pypto_core.ir import ParamDirection

            output = SimpleNamespace(
                name="accepted_ids", direction=ParamDirection.Out, is_distributed=False,
                shape=(10 if BATCH == 8 else 8, ROWS), dtype=DataType.INT32,
            )
            metadata = SimpleNamespace(parameters=[output], comm_context_bindings=())
            with self.assertRaisesRegex(ValueError, "accepted_ids"):
                _validate_native_w13(SimpleNamespace(platform="a5", metadata=metadata))

        @unittest.skipUnless(find_spec("pypto"), "Kernel restore imports PyPTO")
        def test_mismatched_graph_rejected_before_restore(self):
            from dspark_kernel import load_dspark_kernel

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                request = {
                    "model": "DeepseekV41ForCausalLM", "ranks": 8, "cp_size": 1, "lm_head_tp_size": 1,
                    "decode_batch": BATCH, "draft_tokens": 5 if WIDTH == 3 else 3,
                    "engram_table_rows": [], "packed_routed_weights": False,
                }
                pointer = root / "kernel.json"
                pointer.write_text(json.dumps({"request": request}), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Incompatible DSpark request layout"):
                    load_dspark_kernel(root, root / "scratch", "decode", native_w13_sha256="test")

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

        @unittest.skipUnless(find_spec("pypto"), "Rank validation imports PyPTO")
        def test_two_step_decode_validation(self):
            from contextlib import nullcontext
            from types import SimpleNamespace

            import torch
            from v41_rank import _check_decode_step, validate_two_steps

            cache = torch.arange(3 * 4 * 8, dtype=torch.uint8).view(3, 4, 1, 1, 8)
            values = {
                "target_hidden_padded": torch.ones(ROWS + 1, 3, dtype=torch.bfloat16),
                "sample_logits_buf": torch.ones(ROWS + 1, 4),
                "accepted_counts": torch.tensor([1], dtype=torch.int32),
                "accepted_ids": torch.tensor([[7, -1]], dtype=torch.int32),
                "context_slots": torch.tensor([[1], [2], [3]]),
                "draft_window_cache": cache,
            }
            expected = {
                "target_hidden_padded": values["target_hidden_padded"][:ROWS].clone(),
                "sample_logits_buf": values["sample_logits_buf"][:ROWS].clone(),
                "accepted_ids": torch.tensor([7], dtype=torch.int32),
                "context_slots": values["context_slots"].clone(),
                "draft_kv": cache[[0, 1, 2], [1, 2, 3]].reshape(3, 1, 8),
            }
            worker = SimpleNamespace(
                rank=0, group=None, request=SimpleNamespace(active=True, values=values),
                accepted=[], limit=2 * ROWS + 1, delivered=1,
            )

            def step():
                worker.accepted.append(1)
                values["accepted_ids"][0, 0] += 1

            worker.step = step
            with patch("v41_rank.rank_local_stage", return_value=nullcontext()):
                validate_two_steps(worker, [dict(expected, accepted_ids=expected["accepted_ids"] + i) for i in (1, 2)])
            self.assertEqual(worker.accepted, [1, 1])
            values["accepted_ids"][0, 0] = 7
            for name in expected:
                bad = dict(expected, **{name: expected[name] + 1})
                with self.subTest(name=name), self.assertRaises(AssertionError):
                    _check_decode_step(values, bad)
            values["accepted_counts"][0] = 2
            with self.assertRaisesRegex(AssertionError, "accepted length"):
                _check_decode_step(values, expected)

        @unittest.skipUnless(find_spec("pypto"), "Rank handoff imports PyPTO")
        def test_readback_failure_requires_retiring_the_request(self):
            from contextlib import nullcontext
            from unittest.mock import Mock
            import torch
            from v41_rank import DecodeRank
            from v41_state import RequestState

            rank = DecodeRank.__new__(DecodeRank)
            rank.rank = rank.leader = 0
            rank.group = rank.limit = None
            rank.launch = Mock()
            rank.request = RequestState.__new__(RequestState)
            rank.request.active = False
            rank.request.generation = 1
            rank.request.reencoded = 0
            rank.request.values = {
                "accepted_counts": torch.tensor([1]),
                "accepted_ids": torch.full((1, ROWS), 7),
            }
            rank.start(3)
            rank.request.active = True
            with (
                patch("v41_rank.rank_local_stage", return_value=nullcontext()),
                patch("v41_rank.torch.npu", create=True) as npu,
                patch("v41_rank.dist.broadcast"),
            ):
                npu.synchronize.side_effect = [RuntimeError("readback failed"), None]
                with self.assertRaisesRegex(RuntimeError, "readback failed"):
                    rank.step()
                with self.assertRaisesRegex(RuntimeError, "retire"):
                    rank.step()
                rank.launch.assert_called_once()
                self.assertEqual(rank.finish()["accepted_counts"], [])
                rank.start(2)
                rank.request.active = True
                rank.request.generation += 1
                self.assertEqual(rank.step(), [7])
                self.assertEqual(rank.step(), [])
                self.assertEqual(rank.launch.call_count, 2)

        def test_request_buffers_match_graph_capacity(self):
            import torch
            from v41_state import _bind_private_index, _profile_view

            # Only the ten-slot K=5 graph rounds its sixty target rows up to sixty-four.
            rows = BATCH * ROWS
            padded = (rows + 15) // 16 * 16
            shapes = {
                "state_tokens": ((16, ROWS), (BATCH, ROWS)),
                "query_starts": ((17,), (BATCH + 1,)),
                "target_hidden_padded": ((16 * ROWS, 8), (padded, 8)),
                "target_sampled_ids": ((16 * ROWS, 8), (rows, 8)),
                "context_slots": ((3, 16 * ROWS), (3, rows)),
                "draft_table": ((3, 16, 3), (3, BATCH, 3)),
                "query_rope_cos": ((16 * WIDTH, 32), (BATCH * WIDTH, 32)),
                "mtp_token_ids_pool": ((65 * WIDTH,), (65 * WIDTH,)),
            }
            for name, (capacity, expected) in shapes.items():
                value = _profile_view(name, torch.empty(capacity))
                self.assertEqual(tuple(value.shape), expected, name)
                self.assertTrue(value.is_contiguous(), name)

            tables = {f"{family}_index_block_table": torch.zeros(BATCH, 2, dtype=torch.int32)
                      for family in ("c1a", "c2a")}
            _bind_private_index(tables, 3, "cpu")
            self.assertEqual(tuple(tables["native_c1a_lookup"].shape), (3,))
            self.assertFalse(tables["native_c1a_lookup"].any())
            self.assertFalse(tables["native_complete"].any())
            for layer in (2, 8, 14, 20):
                self.assertEqual(tuple(tables[f"native_history_{layer}"].shape), (BATCH, 2))
                self.assertEqual(tuple(tables[f"native_raw_{layer}"].shape), (1, 58368 if layer == 20 else 65536))

        def test_acceptance_ignores_stale_rows(self):
            from v41_state import accepted_tokens

            self.assertEqual(accepted_tokens(1, [7, -1, -1]), [7])
            for count in range(1, ROWS + 1):
                tokens = list(range(count)) + [-1] * (ROWS - count)
                self.assertEqual(accepted_tokens(count, tokens), list(range(count)))
            for count in (0, ROWS + 1):
                with self.assertRaises(ValueError):
                    accepted_tokens(count, list(range(7)))

    unittest.main()
