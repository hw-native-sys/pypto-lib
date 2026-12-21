# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Read-only DSpark assets installed alongside the shared model checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from scripts.v41_dspark_eval.data_io import SITE_MODELS


ROOT = SITE_MODELS / "pypto-lib/v41_dspark_eval"


def private_output(path: Path) -> Path:
    if path.resolve().is_relative_to(ROOT):
        raise ValueError(f"The site cache is read-only. Select a private output directory for {path}")
    return path


def snapshot(identity: str) -> Path:
    return ROOT / "snapshots" / identity / "full_128k_r1"


def model_revision() -> str | None:
    from scripts.v41_dspark_eval.versions import active_versions

    # A driver checkout may contain exactly the pinned model sources.
    model = active_versions().get("pypto_lib", {})
    return model.get("requested") if model.get("status") == "ok" else None


def verified_consumer(consumer: str) -> bool:
    """Allow performance replay only on verified revisions with audited model sources."""
    release = catalog()["replay"]
    revision = model_revision()
    if not revision:
        return False
    # A new upstream commit may change files outside the model. In latest
    # mode only, accept a new revision with identical model and kernel sources.
    consumers = release["consumers"]
    if revision in consumers:
        if consumers[revision] != consumer:
            return False
    elif os.environ.get("V41_EVAL_VERSION_MODE") != "latest" or consumer not in consumers.values():
        return False
    return True


def verified_replay(directory: Path, manifest: dict, consumer: str) -> bool:
    if not verified_consumer(consumer):
        return False
    release = catalog()["replay"]
    capture = (directory / "manifest.json").read_bytes()
    return (hashlib.sha256(capture).hexdigest() == release["manifest_sha256"]
            and manifest == json.loads(capture))


def catalog() -> dict:
    # The checksums for executable archives and cross-version replay live in
    # the checkout. Files on the shared volume cannot authorize themselves.
    return json.loads(Path(__file__).with_name("public_cache.json").read_text(encoding="utf-8"))
