# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Small CPU checks for TP8 file placement and native expert conversion."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from scripts.v41_lowlat_eval import pack


class ExportTest(unittest.TestCase):
    def test_rank_major_output_and_comparison(self):
        values = torch.arange(8 * 3 * 5).view(3, 5, 8).movedim(-1, 0).to(torch.uint8)
        pieces = [("w", i, values[:, i]) for i in range(3)]
        records = {"w": dict(file="w.bin", dtype="uint8", nbytes=values.nbytes)}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            pack._transfer(pieces, records, path)
            written = (path / "w.bin").read_bytes()
            self.assertEqual(written, values.contiguous().numpy().tobytes())
            reference = SimpleNamespace(tensor=lambda key: values.contiguous())
            pack._transfer(pieces, records, path, reference)
            altered = values[:, 2].clone()
            altered[7, 2] += 1
            with self.assertRaisesRegex(ValueError, "rank 7 slot 2"):
                pack._transfer([("w", 2, altered)], records, path, reference)

    def test_incomplete_export_rejected(self):
        records = {"w": dict(file="w.bin", dtype="uint8", nbytes=32)}
        for slot, message in [(0, "Incomplete coverage"), (1, "Out-of-order"), (2, "Invalid")]:
            with TemporaryDirectory() as directory, self.assertRaisesRegex(ValueError, message):
                pack._transfer([("w", slot, torch.zeros(8, 2, dtype=torch.uint8))], records, Path(directory))

    def test_routed_axes_and_padding_before_layout_conversion(self):
        # Identity packers expose the logical values immediately before the model's NZ transforms.
        quant = SimpleNamespace(
            pack_fp4_w13_lanes=lambda gate, up: torch.cat((gate, up), dim=-1),
            pack_fp4_panels=lambda value, tile: value,
            pack_mx_b_scale_banks=lambda scales: scales,
            interleave_w13=lambda g, u: torch.cat((g, u), dim=-1),
        )
        tensors = {}
        for name, n, k in (("w1", 256, 32), ("w3", 256, 32), ("w2", 32, 256)):
            ids = torch.arange(8, dtype=torch.uint8).repeat_interleave(32)
            matrix = ids.expand(n, -1) if name == "w2" else ids[:, None].expand(-1, k)
            tensors[name + ".weight"] = matrix[:, ::2] | (torch.full_like(matrix[:, 1::2], 9) << 4)
            tensors[name + ".scale"] = torch.full((n, k // 32), 120, dtype=torch.uint8)
        values = pack._routed(lambda key: tensors[key[2:]], quant, "x", "draft_", 7)
        fields = {name: value.view(torch.uint8) for name, _, value in values}
        gate, up = fields["draft_routed_w13"].chunk(2, dim=-1)
        self.assertTrue(torch.equal(gate, up))
        down = fields["draft_routed_w2"].transpose(1, 2)
        for weight in (gate, down):
            self.assertEqual(weight[:, 0, 0].tolist(), list(range(8)))
            self.assertFalse(weight[:, :, 32:].any())
        self.assertTrue((gate[:, 1::2, :32] == 9).all())
        self.assertTrue((down[:, :, 1:32:2] == 9).all())
        self.assertTrue((fields["draft_routed_w13_scale"][:, :, 32:64] == 127).all())
        self.assertTrue((fields["draft_routed_w2_scale"][:, 1, :] == 127).all())

        def nz(w13, w2):
            torch.testing.assert_close(w13, fields["draft_routed_w13"])
            torch.testing.assert_close(w2, fields["draft_routed_w2"])
            return w13.flip(-1), w2.flip(-2)

        quant.pack_routed_nz = nz
        for prefix in ("", "draft_"):
            values = pack._routed(lambda key: tensors[key[2:]], quant, "x", prefix, 7, layout="nz")
            result = {name.removeprefix(prefix): value.view(torch.uint8) for name, _, value in values}
            torch.testing.assert_close(result["routed_w13"], fields["draft_routed_w13"].flip(-1))
            torch.testing.assert_close(result["routed_w2"], fields["draft_routed_w2"].flip(-2))
            for key in ("routed_w13_scale", "routed_w2_scale"):
                torch.testing.assert_close(result[key], fields["draft_" + key])
