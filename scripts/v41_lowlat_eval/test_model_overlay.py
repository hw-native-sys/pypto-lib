# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise both supported lowlat layouts without importing the model or native packages."""

import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from scripts.v41_lowlat_eval import model_overlay as overlay


class ModelOverlayTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "source"
        self.target = Path(tmp.name) / "effective"
        self.model = self.source / overlay._MODEL
        self.model.mkdir(parents=True)
        self.driver = Path(__file__).resolve().parents[2] / overlay._MODEL
        for name in overlay._CONTROLS:
            shutil.copyfile(self.driver / name, self.model / name)
        (self.source / "golden").mkdir()
        (self.source / "golden/example").write_text("unchanged")
        self.git("init", "-q")

    def git(self, *args):
        return subprocess.check_output(["git", "-C", self.source, *args], text=True).strip()

    def commit(self):
        self.git("add", ".")
        self.git("-c", "user.name=Fixture", "-c", "user.email=test@example.org", "commit", "-qm", "fixture")

    def test_unmodified_upstream_and_cache(self):
        for name, edits in overlay._CONTROLS.items():
            path = self.model / name
            text = path.read_text()
            for old, new, count in edits:
                self.assertEqual(text.count(new), count)
                text = text.replace(new, old)
            path.write_text(text)
        self.commit()
        result = overlay.prepare_model(self.source, self.target)
        marker = result / overlay._MANIFEST
        manifest = json.loads(marker.read_text())
        self.assertEqual(manifest["source_commit"], self.git("rev-parse", "HEAD"))
        self.assertEqual(len(manifest["changed"]), 5)
        for name in overlay._CONTROLS:
            self.assertEqual((result / overlay._MODEL / name).read_bytes(), (self.driver / name).read_bytes())
        self.assertFalse((result / ".git").exists())
        self.assertEqual((result / "golden/example").read_text(), "unchanged")
        self.assertEqual(self.git("status", "--porcelain"), "")
        inode = marker.stat().st_ino
        self.assertEqual(overlay.prepare_model(self.source, result), result)
        self.assertEqual(marker.stat().st_ino, inode)

    def test_native_controls_and_tampering(self):
        self.commit()
        result = overlay.prepare_model(self.source, self.target)
        self.assertEqual(json.loads((result / overlay._MANIFEST).read_text())["changed"], [])
        data = result / "golden/example"
        data.write_text("local")
        for check in (overlay.prepare_model, overlay.verify_model):
            with self.assertRaisesRegex(ValueError, "Changed"):
                check(self.source, result)
            self.assertEqual(data.read_text(), "local")
        data.unlink()
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            overlay.verify_model(self.source, result)
        data.symlink_to(self.source / "golden/example")
        with self.assertRaisesRegex(ValueError, "symbolic link"):
            overlay.verify_model(self.source, result)

    def test_unsupported_layout_and_dirty_source(self):
        self.commit()
        (self.model / "markov.py").write_text("# changed layout")
        with self.assertRaisesRegex(ValueError, "Dirty"):
            overlay.prepare_model(self.source, self.target)
        self.commit()
        with self.assertRaisesRegex(ValueError, "Unsupported.*markov.py"):
            overlay.prepare_model(self.source, self.target)
        self.assertFalse(self.target.exists())

    def test_unmanaged_targets(self):
        self.commit()
        self.target.mkdir()
        data = self.target / "user-file"
        data.write_text("untouched")
        for target in [self.target, self.source, self.source / "inside", self.source.parent]:
            with self.assertRaises(ValueError):
                overlay.prepare_model(self.source, target)
        self.assertEqual(data.read_text(), "untouched")
