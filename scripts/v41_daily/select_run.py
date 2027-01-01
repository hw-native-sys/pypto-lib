# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Bind both tracking jobs to the site weights and the reviewed natural inputs after sync."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shlex

from reports import dataset, encode, input_versions, read, require


PTOAS_HOME = Path("/usr/local/ptoas")


def replace(path, text):
    temp = path.with_suffix(".new")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def main():
    base = Path(os.environ["TRACK"])
    sources = Path(os.environ["V41_EVAL_SOURCES"])
    pins = json.loads(read(sources / "latest.json"))
    env = json.loads(read(sources / "resolved.json"))
    require(all(env[k]["actual"] == v and env[k]["status"] == "ok"
                for k, v in pins.items() if k != "ptoas"), "Unverified component selection")
    tools = PTOAS_HOME / pins["ptoas"]
    if not tools.is_dir() and os.environ.get("V41_PTOAS_HOME"):
        tools = Path(os.environ["V41_PTOAS_HOME"]).resolve() / pins["ptoas"]
    require(tools.is_dir(), "Selected PTOAS missing")
    inputs = json.loads(read(base / "inputs.json"))
    home = base / "throughput"
    cfg = json.loads(read(home / "config.json"))
    bank = dataset.default_directory()
    capture = input_versions("throughput")
    checkpoint = capture["checkpoint_identity"]
    snap = bank.parent.parent / "dataset_snapshots" / bank.name / checkpoint / "full_128k_r1"
    require(hashlib.sha256((snap / "manifest.json").read_bytes()).hexdigest() == capture["capture_manifest_sha256"],
            "Unapproved throughput capture")
    require(dataset.load(bank, 131072)["dataset_id"] == capture["dataset_id"], "Wrong prompt release")
    cfg.update(version_mode="latest", pins=pins)
    cfg["dump"].update(dataset_dir=str(bank), prompts_file=None, prompt_tokens=131072,
                       requests_per_rank=1, question_only=False, sample_question=None)
    cfg["perf"].pop("ep8_prompts_file", None)
    cfg["paths"].update(
        lib_dir=env["pypto_lib"]["path"], pypto_src=env["pypto"]["path"], simpler_root=env["simpler"]["path"],
        serving_dir=env["pypto_serving"]["path"], workdir=str(home), log_dir=str(home / "logs"),
        model_dir=inputs["checkpoint"], snapshot_dir=str(snap), ptoas_root=str(tools),
        ep8_snapshot_dir=str(home / "snapshots" / bank.name / "full_128k_r8"),
    )
    info = dict(**capture, version_mode="latest", driver=os.environ["V41_DRIVER_SHA"], **pins,
                cann=Path(os.environ["ASCEND_HOME_PATH"]).name.removeprefix("cann-"))
    values = dict(PYPTO_SRC=env["pypto"]["path"], SIMPLER_ROOT=env["simpler"]["path"],
                  V41_EVAL_LIB_ROOT=env["pypto_lib"]["path"], V41_LOWLAT_LIB_ROOT=sources / "lowlat" / pins["pypto_lib"],
                  PTO_ISA_ROOT=env["pto_isa"]["path"], PTOAS_ROOT=tools, PYPTO_SERVING=env["pypto_serving"]["path"],
                  MODEL=inputs["checkpoint"], EPWEIGHTS=inputs["throughput"], WEIGHTS=inputs["lowlat"],
                  SNAP=snap, V41_DATASET=bank)
    replace(home / "config.json", encode(cfg))
    replace(home / "versions.json", encode(info))
    replace(base / "resolved.sh", "".join(f"export {k}={shlex.quote(str(v))}\n" for k, v in values.items()))


if __name__ == "__main__":
    main()
