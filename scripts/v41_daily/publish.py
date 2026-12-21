# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Publish immutable, sanitized A5 evidence and update only the configured PR comments."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess

from reports import BEIJING, MARKER, SUITES, bundle, clean, comment, encode, read, require

REPO = "hw-native-sys/pypto-lib"
FORK = "lwDavid/pypto-lib"
PR = 2198
REF = "refs/heads/reports/pr-2198-daily"
REMOTE = f"https://github.com/{FORK}.git"


def cmd(*args, data=None, cwd=None, timeout=120):
    return subprocess.run(args, cwd=cwd, text=True, input=data, capture_output=True,
                          check=True, timeout=timeout).stdout.strip()


def api(path, body=None):
    args = ["gh", "api", "--hostname", "github.com", path]
    if body is not None:
        args.extend(["--method", "PATCH", "--input", "-"])
    return json.loads(cmd(*args, data=encode({"body": body}) if body is not None else None))


def target(state, suite):
    """Never append a replacement or follow an ID into someone else's discussion."""
    pr = api(f"repos/{REPO}/pulls/{PR}")
    require(pr["state"] == "open" and not pr["locked"] and pr["head"]["repo"]["full_name"] == FORK,
            "PR closed, locked or moved")
    login = api("user")["login"]
    require(login == FORK.split("/")[0], "Unexpected GitHub account")
    number = json.loads(read(state / "comments.json"))[suite]
    require(type(number) is int and number > 0, "Missing comment ID")
    path = f"repos/{REPO}/issues/comments/{number}"
    current = api(path)
    require(current["id"] == number and current["user"]["login"] == login
            and current["issue_url"] == f"https://api.github.com/repos/{REPO}/issues/{PR}"
            and current["body"].startswith(MARKER.format(suite=suite) + "\n"),
            "Comment owner, PR or identity changed")
    return path, current["body"]


def git_publish(state, suite, files, when):
    """Use a dedicated report branch. No checkout, force push or local source tree is involved."""
    repo = state / "reports.git"
    if not repo.exists():
        cmd("git", "init", "--bare", str(repo))

    def git(*args, data=None):
        return cmd("git", "-c", "credential.helper=", "-c", "credential.helper=!gh auth git-credential",
                   "-c", "user.name=lwDavid", "-c", "user.email=lwDavid@users.noreply.github.com",
                   *args, data=data, cwd=repo)

    previous = git("ls-remote", "--heads", REMOTE, REF)
    parent, siblings = [], []
    if previous:
        git("fetch", "--quiet", "--no-tags", REMOTE, REF)
        base = git("rev-parse", "FETCH_HEAD")
        require(base == previous.split()[0], "Report branch changed while preparing the upload")
        parent = ["-p", base]
        for entry in git("ls-tree", base).splitlines():
            name = entry.split("\t")[1]
            require(name in SUITES and entry.startswith("040000 tree "), "Unexpected report branch contents")
            if name != suite:
                siblings.append(entry)
    entries = []
    for name, text in files.items():
        blob = git("hash-object", "-w", "--stdin", data=text)
        entries.append(f"100644 blob {blob}\t{name}")
    folder = git("mktree", data="\n".join(entries) + "\n")
    tree = git("mktree", data="\n".join([*siblings, f"040000 tree {folder}\t{suite}"]) + "\n")
    sha = git("commit-tree", tree, *parent, "-m", f"Reports: refresh {suite} for PR #{PR} on {when}")
    git("push", "--quiet", REMOTE, f"{sha}:{REF}")
    require(git("ls-remote", "--heads", REMOTE, REF).split()[0] == sha, "Could not confirm report push")
    return sha


def tracking_revisions(home, suite, lock):
    """Compare the immutable run selection with both the driver and the deployment."""
    # A lowlat-only deployment can update its entry without invalidating the throughput build.
    release = home if suite == "lowlat" and (home / "driver.sha").exists() else home.parent
    checkout = release / "driver"
    driver = cmd("git", "-C", str(checkout), "rev-parse", "HEAD")
    require(driver == read(release / "driver.sha").strip()
            and not cmd("git", "-C", str(checkout), "status", "--porcelain"), "Unexpected measurement driver")
    pins = json.loads(read(lock))
    require(set(pins) == {"pypto_lib", "pypto", "simpler", "pto_isa", "ptoas", "pypto_serving"}
            and pins == json.loads(read(home.parent / "latest.json")), "Components changed after sync")
    info = json.loads(read(home / "versions.json"))
    require(info["driver"] == driver and info["version_mode"] == "latest"
            and all(info.get(k) == v for k, v in pins.items() if k != "pypto_serving")
            and info["serving"]["pypto_serving"] == pins["pypto_serving"], "Incorrect component provenance")
    if suite == "throughput":
        cfg = json.loads(read(home / "config.json"))
        manifest = read(Path(cfg["paths"]["snapshot_dir"]) / "manifest.json")
        catalog = json.loads(read(checkout / "scripts/v41_dspark_eval/public_cache.json"))["replay"]
        require(cfg["version_mode"] == "latest" and cfg["pins"] == pins
                and hashlib.sha256(manifest.encode()).hexdigest() == catalog["manifest_sha256"]
                and info["snapshot_id"] == json.loads(manifest)["snapshot_id"], "Wrong performance snapshot")
    return {**info, **pins}


def revisions(home, suite):
    """Record the actual decode checkout separately from the producer of the real KV."""
    checkout = home / ("replay" if suite == "throughput" else "driver")
    driver = cmd("git", "-C", str(checkout), "rev-parse", "HEAD")
    require(not cmd("git", "-C", str(checkout), "status", "--porcelain"), "Dirty benchmark checkout")
    if suite == "lowlat":
        info = json.loads(read(home / "versions.json"))
        require(info["pypto_lib"] == driver, "Different lowlat model")
        if "base_driver" in info:
            require(cmd("git", "-C", str(checkout), "rev-parse", "HEAD^") == info["base_driver"]
                    and cmd("git", "-C", str(checkout), "rev-parse", "HEAD:models/deepseek_v4_1_flash_lowlat")
                    == info["model_tree"], "Mismatched lowlat model or adapter")
    else:
        cfg = json.loads(read(home / "config.json"))
        info = dict(cfg["pins"])
        match = re.search(r"/cann-([0-9.]+)(?:/|$)", read(home / "env.sh"), re.M)
        require(match, "Unspecified CANN version")
        capture_dir = Path(cfg["paths"]["snapshot_dir"]).resolve()
        manifest = read(capture_dir / "manifest.json")
        capture = json.loads(manifest)
        catalog = "scripts/v41_dspark_eval/public_cache.json"
        current = json.loads(read(checkout / catalog))["replay"]
        parent = cmd("git", "-C", str(checkout), "rev-parse", "HEAD^")
        require(parent == cmd("git", "-C", str(home / "driver"), "rev-parse", "HEAD")
                and cmd("git", "-C", str(checkout), "diff", "--name-only", parent, driver) == catalog,
                "Replay driver must be a catalog-only change to the declared base")
        old = json.loads(cmd("git", "-C", str(checkout), "show", f"{parent}:{catalog}"))
        consumer = current["consumers"][info["pypto_lib"]]
        old["replay"]["consumers"][info["pypto_lib"]] = consumer
        require(old == json.loads(read(checkout / catalog)), "Unexpected changes to the replay policy")
        digest = hashlib.sha256(manifest.encode()).hexdigest()
        recorded = json.loads(read(home / "replay-provenance.json"))
        patch = cmd("git", "-C", str(checkout), "diff", parent, driver) + "\n"
        require(recorded["base_driver"] == parent and recorded["driver"] == driver
                and recorded["pins"] == cfg["pins"] and recorded["decode_source_identity"] == consumer
                and recorded["replay_patch_sha256"] == hashlib.sha256(patch.encode()).hexdigest()
                and current["manifest_sha256"] == digest == recorded["capture_manifest_sha256"]
                and recorded["snapshot_id"] == capture["snapshot_id"]
                and recorded["capture_source_identity"] == capture["dump_config"]["model_source_identity"]
                and recorded["serving_build"] == capture["dump_config"]["serving_build"]
                and recorded["capture_pins"]["pypto_serving"] == info["pypto_serving"], "Different serving capture")
        info.update(recorded, serving=recorded["capture_pins"], cann=match[1])
    info["driver"] = driver
    return info


def publish(state, suite, source, *, operation="preview"):
    """First installation uses 'upload' and an explicit one-time comment creation."""
    require(not os.environ.get("PYTHONOPTIMIZE"), "Trace verification requires Python assertions")
    require(operation in ("preview", "upload", "refresh") and suite in SUITES, "Unknown operation")
    selection = source.parent / "version-mode"
    mode = read(selection).strip() if selection.is_file() else "fixed"
    require(mode in ("latest", "fixed"), "Unknown measurement mode")
    home = (state / "tracking" if mode == "latest" else state) / suite
    if operation == "refresh":
        path, old = target(state, suite)
    subprocess.run(["bash", home / "verify-run.sh", source], check=True, timeout=300)
    if mode == "latest":
        info = tracking_revisions(home, suite, source.parent / "latest.json")
    else:
        info = dict(revisions(home, suite), version_mode=mode)
    # A fixed measurement may predate the exporter. Its trace is still
    # interpreted by the independently pinned tracking toolchain.
    exporter = home / "env.sh" if mode == "latest" else state / "tracking/shared.sh"
    rows, files = bundle(suite, source, info, env=exporter)
    sources = list((source / "ep64").glob("gb*.json")) if suite == "throughput" else [source / "results.json"]
    dates = [datetime.fromtimestamp(p.stat().st_mtime, BEIJING) for p in sources]
    require(len(dates) == (6 if suite == "throughput" else 1) and len({d.date() for d in dates}) == 1,
            "Expected only this sweep's measurements from a single Beijing day")
    measured = max(dates).timestamp()
    when = max(dates).date().isoformat()
    info["measured_at"] = datetime.fromtimestamp(measured, BEIJING).isoformat(timespec="seconds")
    files["versions.json"] = clean(encode(info))
    if "base_driver" in info:
        name, checkout = ("replay", "replay") if suite == "throughput" else ("calendar", "driver")
        patch = cmd("git", "-C", str(home / checkout), "diff", info["base_driver"], info["driver"])
        files[f"{name}-compat.patch"] = clean(patch) + "\n"
    dest = source / "publication"
    dest.mkdir(exist_ok=True)
    for name, text in files.items():
        (dest / name).write_text(text, encoding="utf-8")
    # Validate every link target and the complete body before any push.
    base = f"https://github.com/{FORK}/blob"
    body = comment(suite, rows, info, f"{base}/PREVIEW/{suite}", measured)
    if operation != "preview":
        require(when == datetime.now(BEIJING).date().isoformat(), "Refusing to publish stale measurements")
        revision = git_publish(state, suite, files, when)
        body = body.replace(f"{base}/PREVIEW/", f"{base}/{revision}/")
    (dest / "comment.md").write_text(body, encoding="utf-8")
    if operation == "refresh":
        require(target(state, suite) == (path, old), "Comment changed during publication")
        saved = api(path, body)
        require(saved["body"] == body and api(path)["body"] == body, "Could not confirm comment update")
    print(f"{operation} {suite} {when} -> {dest / 'comment.md'}", flush=True)


def main():
    import fcntl

    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("preview", "upload", "refresh"))
    parser.add_argument("suite", choices=SUITES)
    parser.add_argument("source", type=Path)
    parser.add_argument("--state", type=Path, required=True)
    args = parser.parse_args()
    state = args.state.resolve()
    with (state / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        publish(state, args.suite, args.source.resolve(), operation=args.operation)


if __name__ == "__main__":
    main()
