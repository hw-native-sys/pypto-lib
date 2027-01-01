# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Exercise prefill version selection with disposable local upstream repositories."""

from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import sync


class SyncTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cache = self.root / "prefill's private cache"
        self.assembler = self.root / "assembler"
        self.assembler.mkdir()
        self.pin = self.commit("pto-isa", "isa.h", "stable")
        self.heads = {
            "pypto_lib": self.commit("pypto-lib", "model", "stable"),
            "pypto": self.commit("pypto", "toolchain/versions.env", "PTOAS_VERSION=v1.2\n"),
            "simpler": self.commit("simpler", "pto_isa.pin", self.pin + "\n"),
        }
        upstream = patch.object(sync, "UPSTREAM", str(self.root))
        env = patch.dict(os.environ, {"PTOAS_ROOT": str(self.assembler), "PYTHONPATH": "existing"})
        for context in (upstream, env):
            context.start()
            self.addCleanup(context.stop)

    def commit(self, name, filename, content):
        repo = self.root / (name + ".git")
        if not repo.exists():
            sync.git("init", "-q", "--initial-branch=main", repo)
            (repo / ".gitignore").write_text("/runtime/\n/build/\n")
            sync.git("add", ".gitignore", cwd=repo)
        path = repo / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
        sync.git("add", filename, cwd=repo)
        sync.git("-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false",
                 "commit", "-qm", "Update", cwd=repo)
        return sync.git("rev-parse", "HEAD", cwd=repo)

    def exports(self):
        script = self.cache / "resolved.sh"
        raw = subprocess.check_output(["bash", "-uc", 'source "$1" && env -0', "test", script], text=True)
        return dict(item.split("=", 1) for item in raw.split("\0") if item)

    def test_resolve_and_track_main(self):
        expected = {**self.heads, "pto_isa": self.pin, "ptoas": "1.2"}
        with patch.object(sync, "main_head", wraps=sync.main_head) as probe:
            self.assertEqual(sync.sync(self.cache), expected)
            self.assertCountEqual([args[0][0] for args in probe.call_args_list], sync.TRACKED)
        self.assertEqual(json.loads((self.cache / "latest.json").read_text()), expected)
        env = self.exports()
        for key, field in (("PREFILL_PTO_LIB", "pypto_lib"), ("PYPTO_ROOT", "pypto"),
                           ("SIMPLER_ROOT", "simpler"), ("PTO_ISA_ROOT", "pto_isa")):
            self.assertEqual(sync.git("rev-parse", "HEAD", cwd=env[key]), expected[field])
        self.assertEqual(env["PREFILL_PTO_PYTHON"], env["SIMPLER_ROOT"] + "/.venv/bin/python")
        self.assertEqual(env["PTOAS_ROOT"], str(self.assembler))
        self.assertEqual(env["PYTHONPATH"].split(":")[0], env["PYPTO_ROOT"] + "/python")
        self.assertTrue(env["PYTHONPATH"].endswith(":existing"))
        # Updating only the runtime still needs a separate native build.
        new = self.commit("simpler", "feature", "new")
        self.assertEqual(sync.sync(self.cache), dict(expected, simpler=new))
        self.assertNotEqual(self.exports()["PYPTO_ROOT"], env["PYPTO_ROOT"])
        self.assertEqual(sync.git("rev-parse", "HEAD", cwd=env["SIMPLER_ROOT"]), expected["simpler"])

    def test_fixed_lock_never_queries_main(self):
        fixed = {**self.heads, "pto_isa": self.pin, "ptoas": "1.2"}
        with patch.object(sync, "main_head", side_effect=AssertionError("fixed mode queried main")):
            self.assertEqual(sync.sync(self.cache, pins=fixed), fixed)
        self.assertEqual(json.loads((self.cache / "latest.json").read_text()), fixed)

    def test_fixed_lock_rejects_toolchain_disagreement(self):
        fixed = {**self.heads, "pto_isa": "0" * 40, "ptoas": "1.2"}
        with patch.object(sync, "main_head", side_effect=AssertionError("fixed mode queried main")):
            with self.assertRaisesRegex(ValueError, "pto_isa pin disagrees"):
                sync.sync(self.cache, pins=fixed)
        self.assertFalse((self.cache / "latest.json").exists())

    def test_invalid_or_dirty_sources_do_not_publish(self):
        sync.sync(self.cache)
        before = (self.cache / "latest.json").read_text()
        model = Path(self.exports()["PREFILL_PTO_LIB"]) / "model"
        model.write_text("uncommitted change")
        with self.assertRaisesRegex(ValueError, "clean checkout"):
            sync.sync(self.cache)
        self.assertEqual(model.read_text(), "uncommitted change")
        model.write_text("stable")
        self.commit("simpler", "pto_isa.pin", "../wrong")
        with self.assertRaisesRegex(ValueError, "Invalid"):
            sync.sync(self.cache)
        self.assertEqual((self.cache / "latest.json").read_text(), before)

    def test_no_stale_fallback_or_ambiguous_assembler_pin(self):
        sync.sync(self.cache)
        with patch.object(sync, "git", return_value="bad refs/heads/main"):
            with self.assertRaisesRegex(ValueError, "Invalid main"):
                sync.sync(self.cache)
        self.commit("pypto", "toolchain/versions.env", "PTOAS_VERSION=v1.2\nPTOAS_VERSION=invalid\n")
        with self.assertRaisesRegex(ValueError, "Invalid PyPTO"):
            sync.sync(self.cache)
        self.assertEqual(json.loads((self.cache / "latest.json").read_text())["pypto"], self.heads["pypto"])

    def test_build_uses_selected_assembler_and_fails_closed(self):
        exe = self.assembler / "ptoas.sh"
        exe.write_text("#!/bin/sh\necho ptoas 1.1\n")
        exe.chmod(0o700)
        with self.assertRaisesRegex(ValueError, "PTOAS"):
            sync.sync(self.cache, build=True)
        exe.write_text("#!/bin/sh\necho ptoas 1.2\n")
        builder = self.root / "build-toolchain.sh"
        with patch.object(sync, "__file__", str(self.root / "sync.py")):
            builder.write_text("exit 1\n")
            with self.assertRaises(subprocess.CalledProcessError):
                sync.sync(self.cache, build=True)
            self.assertFalse((self.cache / "latest.json").exists())
            self.assertFalse((self.cache / "resolved.sh").exists())
            builder.write_text('test -d "$1/runtime/build/pto-isa/.git" && test -x "$PTOAS_ROOT/ptoas.sh"\n')
            self.assertEqual(sync.sync(self.cache, build=True)["ptoas"], "1.2")

    def compiler_fixture(self):
        original, patched = "old\n", "corrected\n"
        diff = self.root / "remap.patch"
        diff.write_text(f"--- a/{sync.INIT_MEMREF}\n+++ b/{sync.INIT_MEMREF}\n@@ -1 +1 @@\n-old\n+corrected\n")
        self.commit("pypto", sync.INIT_MEMREF, original)
        overrides = patch.multiple(
            sync, INIT_ORIGINAL=sha256(original.encode()).hexdigest(),
            INIT_PATCHED=sha256(patched.encode()).hexdigest(),
            INIT_PATCH=diff, INIT_DIGEST=sha256(diff.read_bytes()).hexdigest(),
        )
        overrides.start()
        self.addCleanup(overrides.stop)

    def test_verified_compiler_patch_and_reuse(self):
        self.assertEqual(sha256(sync.INIT_PATCH.read_bytes()).hexdigest(), sync.INIT_DIGEST)
        self.compiler_fixture()
        pins = sync.sync(self.cache)
        self.assertEqual(pins["init_memref_patch"], sync.INIT_DIGEST)
        pair = Path(self.exports()["PYPTO_ROOT"])
        source = pair / sync.INIT_MEMREF
        self.assertEqual(source.read_text(), "corrected\n")
        self.assertEqual(sync.git("rev-parse", "HEAD", cwd=pair), pins["pypto"])
        self.assertEqual(sync.sync(self.cache), pins)
        for digest in (None, "0" * 64):
            with self.assertRaises(ValueError):
                sync.verify(pair, pins["pypto"], digest)
        (pair / "extra").touch()
        with self.assertRaisesRegex(ValueError, "verified InitMemRef"):
            sync.sync(self.cache)
        (pair / "extra").unlink()
        source.write_text("unexpected\n")
        with self.assertRaisesRegex(ValueError, "verified InitMemRef"):
            sync.sync(self.cache)
        self.assertEqual(source.read_text(), "unexpected\n")
        source.write_text("corrected\n")
        sync.git("add", sync.INIT_MEMREF, cwd=pair)
        with self.assertRaisesRegex(ValueError, "verified InitMemRef"):
            sync.sync(self.cache)

    def test_patch_integrity_and_new_compiler_source(self):
        self.compiler_fixture()
        sync.INIT_PATCH.write_text("unapproved patch")
        with self.assertRaisesRegex(ValueError, "Unexpected InitMemRef"):
            sync.sync(self.cache)
        self.commit("pypto", sync.INIT_MEMREF, "upstream fix\n")
        pins = sync.sync(self.cache)
        pair = Path(self.exports()["PYPTO_ROOT"])
        self.assertNotIn("init_memref_patch", pins)
        self.assertEqual((pair / sync.INIT_MEMREF).read_text(), "upstream fix\n")
        (pair / sync.INIT_MEMREF).write_text("corrected\n")
        with self.assertRaisesRegex(ValueError, "verified InitMemRef"):
            sync.verify(pair, pins["pypto"], sync.INIT_DIGEST)

    def test_build_rechecks_patch_before_publishing(self):
        self.compiler_fixture()
        builder = self.root / "build-toolchain.sh"
        builder.write_text(f'echo unexpected >> "$1/{sync.INIT_MEMREF}"\n')
        with patch.object(sync, "__file__", str(self.root / "sync.py")), patch.object(sync, "check_assembler"):
            with self.assertRaisesRegex(ValueError, "verified InitMemRef"):
                sync.sync(self.cache, build=True)
        self.assertFalse((self.cache / "latest.json").exists())


if __name__ == "__main__":
    unittest.main()
