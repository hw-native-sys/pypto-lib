# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Verified, read-only checkpoint lookups for the first dataset prompt."""

import hashlib
import os
from pathlib import Path
import shutil
import stat
import tempfile

ROOT = Path("/data/disk2/models/pypto-lib/v41_dspark_eval/dataset_engram")
DATASET = "047d69583934ecb69753f208264ce6bf0980392826ae380e7fd30cfe91ad240e"
CHECKPOINT = "d7695d5e35774fff0a50a9d1d99f12781654fd11e5011a19a7c859955d57b114"
PROMPT = "73471385881031e7b148e22eb31491bbe9a22283a018402a34e113b433636a17"
FILES = {
    "map.pt": (70178197, "fc34fa1753da916c7d435a206556c1b1aacb5a8619c7899b2695c8ee57db0713"),
    "layer-1.pt": (585599205, "0ab8f9c5609193f62a08db1e90256159cd90a79be69dc27eb8f03ddca28a9e66"),
    "layer-14.pt": (585602477, "a33cada6398ee3a6f6a09acf8badae28dff3b52b5c5688c9cf62e76547539eab"),
}


def checkpoint_identity(model_dir):
    """Use the common checkpoint metadata format without importing a decode suite."""
    root = model_dir.resolve(strict=True)
    digest = hashlib.sha256(str(root).encode())
    for name in ("config.json", "tokenizer.json", "model.safetensors.index.json"):
        path = root / name
        if path.is_file():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    for shard in sorted(root.glob("*.safetensors")):
        info = shard.stat()
        digest.update(f"{shard.name}:{info.st_size}:{info.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def verify_files(directory):
    """Hash all private copies before loading any Torch object."""
    for name, (size, expected) in FILES.items():
        path = directory / name
        if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size != size:
            raise ValueError(f"Unexpected Engram cache file {name}")
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Incorrect Engram cache digest for {name}")

    import torch

    plan = torch.load(directory / "map.pt", map_location="cpu", mmap=True, weights_only=True)
    if plan["input_sha256"] != PROMPT or plan["layer_ids"] != [1, 14]:
        raise ValueError("Unexpected shared Engram plan")


def restore(directory, checkpoint, dataset_id, prompt_sha):
    """Return False on a cache miss. A malformed or mismatched release is an error."""
    root = Path(os.getenv("PREFILL_DATASET_ENGRAM_ROOT", ROOT))
    if not root.is_absolute() or directory.resolve().is_relative_to(root.resolve()):
        raise ValueError("Use an absolute shared cache and a separate private working directory")
    if dataset_id != DATASET:
        return False
    parent = root / DATASET
    source = parent / CHECKPOINT
    if any(p.is_symlink() for p in (root, parent, source)):
        raise ValueError("Shared Engram directories cannot be symlinks")
    if not source.exists():
        return False
    if prompt_sha != PROMPT or checkpoint_identity(checkpoint) != CHECKPOINT:
        raise ValueError("Shared Engram prompt or checkpoint identity mismatch")
    if not source.is_dir() or {p.name for p in source.iterdir()} != set(FILES):
        raise ValueError("Incomplete shared Engram cache")

    with tempfile.TemporaryDirectory(prefix=".lookup-", dir=directory) as staging:
        private = Path(staging)
        for name, (size, _) in FILES.items():
            path = source / name
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o222 or info.st_size != size:
                raise ValueError(f"Expected a read-only shared Engram file {name}")
            shutil.copyfile(path, private / name)
        verify_files(private)
        if checkpoint_identity(checkpoint) != CHECKPOINT:
            raise ValueError("Checkpoint changed while copying the shared Engram cache")
        private.rename(directory / "lookup")
    print(f"Verified shared Engram for dataset {DATASET} and checkpoint {CHECKPOINT}", flush=True)
    return True
