# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static Host swimlane rendering and publication safety."""

import json
from pathlib import Path
import sys
import unittest
from xml.etree import ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))

from reports import clean
from swimlane import render_svg


def steps(count=10, submits=1, offset=0):
    rows = []
    for i in range(count):
        t = offset + 20000 * i
        rows.append(
            dict(
                submit=[[t + j * 50, t + j * 50 + 30] for j in range(submits)],
                dispatch=[[t + 400 + j, t + 404 + j] for j in range(8)],
                prepare=[[t + 500 + j, t + 7000 + j] for j in range(8)],
                device=[[t + 7500 + j, t + 19300 + j] for j in range(8)],
                complete=[[t + 19990 + j, t + 19993 + j] for j in range(8)],
            )
        )
    return rows


class SwimlaneTests(unittest.TestCase):
    def test_export_is_static_and_covers_both_workloads(self):
        for case, count, submits, zoom in (("B8", 10, 1, "4–7"), ("128K", 100, 8, "49–52")):
            with self.subTest(case=case):
                svg = render_svg(case, steps(count, submits), 8.2, 351.1)
                self.assertEqual(clean(svg), svg)
                root = ET.fromstring(svg)
                self.assertIn(f"Steps {zoom}", svg)
                self.assertIn("8.200 ms", svg)
                self.assertIn("351.1 µs", svg)
                self.assertEqual(svg.count(" · Submit · "), submits * 4)
                for name in ("Dispatch", "Native Prepare", "Device execution", "Complete"):
                    self.assertEqual(svg.count(f" · {name} · "), 4 * 8)
                overview = [e for e in root.findall("{*}path") if "stroke" in e.attrib]
                self.assertEqual(len(overview), 2 * 8)
                self.assertTrue(all(e.get("d").count("M") == count for e in overview))
                for e in root.iter():
                    self.assertIn(e.tag.split("}")[-1], ("svg", "title", "desc", "text", "rect", "path"))
                    self.assertFalse(any(a.startswith("on") or "href" in a for a in e.attrib))

    def test_rebuild_is_independent_of_epoch_and_json_order(self):
        reordered = json.loads(json.dumps(steps(offset=1000000000), sort_keys=True))
        self.assertEqual(render_svg("B64", steps(), 8.2, 351), render_svg("B64", reordered, 8.2, 351))

    def test_invalid_trace_never_gets_an_image(self):
        original = steps()
        for case, rows, gap, uncertainty in (
            ("<script>", original, 0, 0),
            ("B8", [], 0, 0),
            ("B8", original, float("nan"), 0),
            ("B8", original, 0, float("inf")),
            ("B8", [{**original[0], "raw": "private"}] + original, 0, 0),
            ("B8", [{**original[0], "device": [[2, 1]] * 8}] + original, 0, 0),
            ("B8", [{**original[0], "dispatch": [[0, 1]] * 7}] + original, 0, 0),
            ("B8", [{**original[0], "submit": [[0, "<script>"]]}] + original, 0, 0),
        ):
            with self.assertRaises(ValueError):
                render_svg(case, rows, gap, uncertainty)


if __name__ == "__main__":
    unittest.main()
