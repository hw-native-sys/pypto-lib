# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Apply the lowlat measurement controls to a private copy of a pinned upstream model."""

from __future__ import annotations

import ast
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile


_MODEL = Path("models/deepseek_v4_1_flash_lowlat")
_MANIFEST = ".lowlat-overlay.json"
_SLOT_COMMENT = "# All rows may choose disjoint experts. Align the packed int32 IDs to 32 bytes."
_DECISION = "            decision = pl.full([1, SAMPLED_IDS_PAD], dtype=pl.INT32, value=0)"

# Older revisions use the ordinary rejection sampler.
_CONTROLS = {
    "config.py": [
        ("DECODE_BATCH = 1\nDSPARK_SPEC_TOKENS = 5\n",
         '''# The real-weight latency driver selects a separate static graph. Keep the
# ordinary model and its natural rejection sampler unchanged by default.
_latency_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
_latency_parser.add_argument("--lowlat-fixed-five", action="store_true")
_fixed_five = _latency_parser.parse_known_args()[0].lowlat_fixed_five
FIXED_ACCEPT = 5 if _fixed_five else 0
DECODE_BATCH = 1
DSPARK_SPEC_TOKENS = 7 if _fixed_five else 5
''', 1),
    ],
    "markov.py": [
        ('if (D, MARKOV_RANK, DSPARK_QUERY_WIDTH) != (5120, 256, 5):\n'
         '    raise ValueError("Markov recurrence requires hidden_size=5120, rank=256, and five steps")',
         'if (D, MARKOV_RANK) != (5120, 256) or DSPARK_QUERY_WIDTH not in (5, 7):\n'
         '    raise ValueError("Markov recurrence requires hidden_size=5120, rank=256, and five or seven steps")', 1),
        ("row * 5 + step", "row * DSPARK_QUERY_WIDTH + step", 1),
        ("confidence_state = pl.create_tensor([batch, 80]",
         "confidence_state = pl.create_tensor([batch, DSPARK_QUERY_WIDTH * 16]", 1),
    ],
    "sample.py": [
        ("from .config import FLASH as M", "from .config import FIXED_ACCEPT, FLASH as M", 1),
        ("                        decision_flag = pl.cast(1, pl.INT32)\n" + _DECISION,
         '''                        decision_flag = pl.cast(1, pl.INT32)
            # Preserve the target sample at the boundary. The initial anchor
            # has no proposals, so only full verification steps are controlled.
            if FIXED_ACCEPT > 0:
                if slot >= 0:
                    decision_flag = pl.cast(-1, pl.INT32)
                    if row < FIXED_ACCEPT - 1:
                        token = pl.read(row_proposals, [row, 0])
                        decision_flag = pl.cast(1, pl.INT32)
''' + _DECISION, 1),
    ],
    "target_layers.py": [
        ("TOPK = M.num_experts_per_tok\n", f"TOPK = M.num_experts_per_tok\n{_SLOT_COMMENT}\n"
         "ROUTE_SLOTS = (T * TOPK + 7) // 8 * 8\n", 1),
        ("N_EXPERTS, TOPK, T, 40,", "N_EXPERTS, TOPK, T, ROUTE_SLOTS,", 2),
    ],
    "dspark_drafter.py": [
        ("TOPK = DSPARK_NUM_EXPERTS_PER_TOK\n", f"TOPK = DSPARK_NUM_EXPERTS_PER_TOK\n{_SLOT_COMMENT}\n"
         "ROUTE_SLOTS = (DRAFT_T * TOPK + 7) // 8 * 8\n", 1),
        ("N_EXPERTS, TOPK, DRAFT_T, 16,", "N_EXPERTS, TOPK, DRAFT_T, ROUTE_SLOTS,", 1),
    ],
}


# K=7 models with fused TP8 verification already size the graph and route
# buffers. Apply the replay policy at the common commit point until the
# selected revision exposes the native flag.
_K7_CONTROLS = {
    "config.py": [
        ("_options = _parser.parse_known_args()[0]",
         '_parser.add_argument("--lowlat-fixed-five", action="store_true")\n'
         "_options = _parser.parse_known_args()[0]\n"
         "FIXED_ACCEPT = 5 if _options.lowlat_fixed_five else 0", 1),
    ],
    "decode_metadata.py": [
        ("    DSPARK_QUERY_WIDTH,\n", "    DSPARK_QUERY_WIDTH,\n    FIXED_ACCEPT,\n", 1),
        ("                        accepted = pl.cast(matched + 1, pl.INT32)",
         """                        if FIXED_ACCEPT > 0:
                            matched = pl.min(count, FIXED_ACCEPT - 1)
                        accepted = pl.cast(matched + 1, pl.INT32)""", 1),
        ("                    token = pl.read(sampled_ids, [work, 0])",
         """                    token = pl.read(sampled_ids, [work, 0])
                    if FIXED_ACCEPT > 0:
                        if offset < accepted - 1:
                            slot = pl.read(slot_ids, [request])
                            token = pl.cast(pl.read(state_tokens, [slot, offset + 1]), pl.INT32)""", 1),
    ],
}


def _adapt(name: str, text: str, edits) -> str:
    for old, new, count in edits:
        # Strip the exact already-adapted text when checking uniqueness. A
        # replacement can include its own anchor, as with the TOPK definitions.
        if text.count(new) == count and old not in text.replace(new, ""):
            continue
        if new in text or text.count(old) != count:
            raise ValueError(f"Unsupported lowlat source layout in {name} near {old.splitlines()[0]!r}")
        text = text.replace(old, new)
    return text


def _git(source: Path, *args: str) -> bytes:
    return subprocess.check_output(["git", "-C", source, *args])


def _expected(source: Path) -> dict[Path, bytes]:
    """Reconstruct tracked inputs from HEAD, excluding workspace files, Git metadata and build products."""
    if Path(_git(source, "rev-parse", "--show-toplevel").decode().strip()) != source:
        raise ValueError("Expected a pypto-lib checkout root")
    revision = _git(source, "rev-parse", "HEAD").decode().strip()
    if _git(source, "status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"Dirty lowlat source checkout: {source}")
    payload = _git(source, "archive", "--format=tar", revision, "models", "golden")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:") as archive:
        for member in archive:
            if member.isdir():
                continue
            path = Path(member.name)
            if not member.isfile() or ".." in path.parts or path.parts[0] not in ("models", "golden"):
                raise ValueError(f"Invalid model archive member: {path}")
            files[path] = archive.extractfile(member).read()
    changed = []
    controls = _CONTROLS
    config = files.get(_MODEL / "config.py", b"")
    if b"TARGET_ROUTE_SLOTS =" in config:
        controls = {} if b"--lowlat-fixed-five" in config else _K7_CONTROLS
    for name, edits in controls.items():
        path = _MODEL / name
        if path not in files:
            raise ValueError(f"Missing upstream lowlat module: {path}")
        result = _adapt(name, files[path].decode(), edits).encode()
        ast.parse(result, filename=str(path))
        if result != files[path]:
            changed.append(str(path))
            files[path] = result
    manifest = {
        "source_commit": revision, "changed": sorted(changed),
        "files": {str(path): hashlib.sha256(data).hexdigest() for path, data in files.items()},
    }
    files[Path(_MANIFEST)] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


def _paths(source: Path, target: Path) -> tuple[Path, Path]:
    source = source.resolve()
    if target.is_symlink():
        raise ValueError(f"Refusing a symbolic link at {target}")
    target = target.resolve()
    if source.is_relative_to(target) or target.is_relative_to(source):
        raise ValueError("Lowlat source and overlay must be separate directories")
    return source, target


def verify_model(source: Path, target: Path) -> Path:
    """Verify the full effective tree against the selected revision and the current controls."""
    source, target = _paths(source, target)
    if not (target / _MANIFEST).is_file():
        raise ValueError(f"Missing lowlat overlay at {target}. Run sync with a fresh destination.")
    files = _expected(source)
    directories = {parent for path in files for parent in path.parents}
    for path in target.rglob("*"):
        if path.is_symlink():
            raise ValueError(f"Unexpected symbolic link: {path}")
        relative = path.relative_to(target)
        if path.is_dir():
            if relative not in directories and not (path.name == "__pycache__" and relative.parent in directories):
                raise ValueError(f"Unexpected lowlat overlay directory: {path}")
            continue
        if path.parent.name == "__pycache__" and path.suffix == ".pyc":
            continue
        expected = files.pop(relative, None)
        if expected is None or not path.is_file() or path.read_bytes() != expected:
            raise ValueError(f"Changed lowlat overlay: {path}")
    if files:
        raise ValueError(f"Incomplete lowlat overlay, missing {next(iter(files))}")
    return target


def prepare_model(source: Path, target: Path) -> Path:
    """Publish an isolated overlay once. Existing trees are verified and never rebuilt in place."""
    source, target = _paths(source, target)
    if not target.exists():
        files = _expected(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent, prefix=".lowlat-") as temp:
            staged = Path(temp) / "tree"
            for relative, content in files.items():
                dest = staged / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(content)
            if not target.exists():
                staged.rename(target)
    return verify_model(source, target)
