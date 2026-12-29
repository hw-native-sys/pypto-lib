import json
from pathlib import Path
import tempfile
import unittest

import torch

from scripts.v41_lowlat_eval import accuracy, eval as lowlat_eval
from scripts.v41_lowlat_eval.scenario import DRAFT_TOKENS, TP, WIDTH
from scripts.v41_lowlat_eval.validation import verify_step


def _step_outputs(anchor, accepted, drafts, *, width=WIDTH, limit=20000, generation=7, eos_id=None):
    count = len(accepted)
    stopped = eos_id is not None and accepted[-1] == eos_id
    ids = torch.full((TP, 1, WIDTH), -1, dtype=torch.int32)
    ids[:, 0, :count] = torch.tensor(accepted, dtype=torch.int32)
    state_tokens = torch.zeros((TP, 1, WIDTH), dtype=torch.int64)
    state_tokens[:, 0, 0] = accepted[-1]
    if not stopped:
        state_tokens[:, 0, 1:] = torch.tensor(drafts, dtype=torch.int64)
    state_meta = torch.zeros((TP, 1, 16), dtype=torch.int32)
    state_meta[:, 0, :6] = torch.tensor(
        [0 if stopped else 1, generation, anchor + count, anchor + count, 0 if stopped else DRAFT_TOKENS, limit],
        dtype=torch.int32,
    )
    return {
        "accepted_counts": torch.full((TP, 1), count, dtype=torch.int32),
        "accepted_ids": ids,
        "draft_ids": torch.tensor(drafts, dtype=torch.int32).view(1, 1, DRAFT_TOKENS).expand(TP, 1, DRAFT_TOKENS).clone(),
        "confidences": torch.full((TP, 1, DRAFT_TOKENS), 0.9, dtype=torch.float32),
        "active_widths": torch.full((TP, 1), width, dtype=torch.int32),
        "committed": torch.full((TP, 1), 0 if stopped else 1, dtype=torch.int32),
        "last_sampled": torch.full((TP, 1), accepted[-1], dtype=torch.int64),
        "state_meta": state_meta,
        "state_tokens": state_tokens,
    }


class TestLowlatAccuracy(unittest.TestCase):
    def test_verify_step_natural_variable_accept_and_eos(self):
        prev = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int64)
        drafts = [21, 22, 23, 24, 25, 26, 27]
        # Accept 3 tokens: 2 previous drafts (11, 12) + 1 target correction (99)
        out = _step_outputs(16384, [11, 12, 99], drafts)
        got = verify_step(out, anchor=16384, generation=7, limit=20000, previous=prev,
                          width=WIDTH, vocab=1000, greedy=True, accept=None, eos_token_id=2)
        self.assertEqual(got, [11, 12, 99])

        # Accept EOS on boundary: valid=0, draft_count=0, committed=0 passes cleanly
        out_eos = _step_outputs(16387, [11, 2], drafts, eos_id=2)
        got_eos = verify_step(out_eos, anchor=16387, generation=7, limit=20000, previous=prev,
                              width=WIDTH, vocab=1000, greedy=True, accept=None, eos_token_id=2)
        self.assertEqual(got_eos, [11, 2])

    def test_verify_step_natural_rejects_zero_or_divergent_count(self):
        prev = torch.tensor([10, 11, 12, 13, 14, 15, 16, 17], dtype=torch.int64)
        out = _step_outputs(16384, [11, 99], [21, 22, 23, 24, 25, 26, 27])
        out["accepted_counts"][3, 0] = 3
        with self.assertRaises(ValueError):
            verify_step(out, anchor=16384, generation=7, limit=20000, previous=prev,
                        width=WIDTH, vocab=1000, greedy=True, accept=None, eos_token_id=2)

    def test_decode_tokens_stdlib_byte_bpe_utf8(self):
        b2u = {b: ch for ch, b in accuracy._U2B.items()}
        enc = lambda s: "".join(b2u[b] for b in s.encode("utf-8"))
        tok_json = {
            "model": {"vocab": {enc("Hello"): 0, enc(" 世界"): 1, enc("!"): 2}},
            "added_tokens": [{"id": 3, "content": "<｜end▁of▁sentence｜>", "special": True}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            (ckpt / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
            text, ok = accuracy.decode_tokens(ckpt, [0, 1, 2, 3], skip_special_tokens=False)
            self.assertTrue(ok)
            self.assertEqual(text, "Hello 世界!<｜end▁of▁sentence｜>")
            clean, ok2 = accuracy.decode_tokens(ckpt, [0, 1, 2, 3], skip_special_tokens=True)
            self.assertTrue(ok2)
            self.assertEqual(clean, "Hello 世界!")

    def test_write_accuracy_report_and_cli_parsing(self):
        args_prep = lowlat_eval.parser().parse_args(["prepare", "--with-accuracy", "--contexts", "16384,131072,262144"])
        self.assertTrue(args_prep.with_accuracy)
        args_pa = lowlat_eval.parser().parse_args(["prepare-accuracy"])
        self.assertEqual(args_pa.command, "prepare-accuracy")
        args_acc = lowlat_eval.parser().parse_args(["accuracy", "-d", "0,1,2,3,4,5,6,7", "--min-tokens", "64"])
        self.assertEqual(args_acc.command, "accuracy")
        self.assertEqual(args_acc.min_tokens, 64)

        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            records = [{
                "prompt_tokens": 16384, "anchor": 16384, "final_anchor": 16450,
                "steps": 14, "accepted_counts": [1] + [5] * 13, "accepted_tokens": 66,
                "mean_accepted": 4.714, "steady_mean_accepted": 5.0,
                "eos_reached": False, "eos_position": None,
                "state_checks_passed": True, "reference": None,
                "utf8_valid": True, "passed": True,
                "token_ids": [284, 305, 5117, 277], "decoded_text": "The answer is clear.",
            }]
            accuracy.write_accuracy_report(out, records, "zh")
            md = (out / "accuracy.md").read_text(encoding="utf-8")
            self.assertIn("The answer is clear.", md)
            self.assertIn("PASS", md)
            self.assertTrue((out / "accuracy.json").is_file())


if __name__ == "__main__":
    unittest.main()
