# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Build and verify the shared collection of exact-length, single-document prompts."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
from pathlib import Path
import re
import struct
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
LENGTHS = (16384, 131072)
TOKENIZER = "c90dfa01249db1be4245780a052ede752e1361c612ac6d08e2bdada7d599476b"
BEGIN = "<｜begin▁of▁sentence｜><｜User｜>"
REPLY = "<｜Assistant｜></think>"
ROOT = Path("/data/disk2/models/pypto-lib/v41_dspark_eval/datasets")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _books():
    books = json.loads((HERE / "sources.json").read_bytes())
    _require(len(books) == len({b["id"] for b in books}) == 8, "Expected eight distinct books")
    for b in books:
        _require(re.fullmatch(r"pg[0-9]+", b["id"]), "Invalid book ID")
        _require(
            b["language"] in ("en", "zh")
            and b["question"].strip()
            and b["answer"] in "0123456789"
            and len(b["answer"]) == 1,
            "Invalid reading question",
        )
    return books


def _read_book(book, sources):
    if sources is None:
        _require(
            re.fullmatch(
                r"https://raw.githubusercontent.com/GITenberg/[^/]+/[0-9a-f]{40}/[^/]+", book["url"]
            ),
            "Expected an immutable source URL",
        )
        with urllib.request.urlopen(book["url"], timeout=90) as response:
            raw = response.read(16 << 20)
    else:
        raw = (sources / (book["id"] + ".txt")).read_bytes()
    _require(_sha(raw) == book["sha256"], f"Source checksum mismatch for {book['id']}")
    text = raw.decode("utf-8-sig").replace("\r\n", "\n")
    start = text.index(book["start"])
    stop = text.index(book["end"], start + len(book["start"]))
    return text[start:stop].strip()


def _reflow(text, language):
    """Preserve paragraph breaks. Remember the original printed line breaks for exact fitting."""
    parts, breaks, size = [], [], 0
    for line in text.splitlines():
        if not line.strip():
            if parts and parts[-1] != "\n\n":
                parts.append("\n\n")
                size += 2
            continue
        if parts and parts[-1] != "\n\n":
            if language == "zh" and (line.startswith("\u3000") or len(parts[-1]) < 28):
                sep = "\n"
            else:
                sep = "" if language == "zh" else " "
                breaks.append((size, len(sep)))
            parts.append(sep)
            size += len(sep)
        parts.append(line)
        size += len(line)
    return "".join(parts), breaks


def _wrap(text, edits):
    start, out = 0, []
    for offset, width in edits:
        out.extend((text[start:offset], "\n"))
        start = offset + width
    return "".join(out) + text[start:]


def _fit(book, original, tokenizer):
    """End on complete sentences. Use only source whitespace to meet both token budgets."""
    zh = book["language"] == "zh"
    text, breaks = _reflow(original, book["language"])
    head = BEGIN + book["title"] + "\n\n"
    tail = "\n\n" + ("问题：" if zh else "Question: ") + book["question"] + REPLY
    boundary = r"[。！？．][」』’”'）]*" if zh else r"""[.!?]["'’”)]*(?=\s)"""
    ends = [m.end() for m in re.finditer(boundary, text)]

    def encode(s):
        return tokenizer.encode(s, add_special_tokens=False)

    def count(s):
        return len(encode(s).ids)

    edits, previous = [], ""
    for length in LENGTHS:
        rendered = _wrap(text, edits)
        # Estimate the cut, then re-encode the entire chat to account for
        # tokenizer merges at the boundaries.
        extra = sum(1 - w for _, w in edits)
        trial = encode(head + rendered[: length * (3 if zh else 7)])
        _require(len(trial.ids) > length, f"Book too short: {book['id']}")
        guess = trial.offsets[length - count(tail) - 1][1] - len(head) - extra
        index = bisect.bisect_right(ends, guess) - 1
        _require(index >= 0, "No sentence fits")
        stop = ends[index]
        missing = length - count(head + rendered[: stop + extra] + tail)
        while missing < 0 and index > 0:
            index -= 1
            stop = ends[index]
            missing = length - count(head + rendered[: stop + extra] + tail)
        _require(missing >= 0, "No sentence fits the token budget")
        # Some hard wraps split a tokenizer word. Only restore wraps that
        # add exactly one token. All non-whitespace characters stay intact.
        chosen = []
        for pos, width in breaks:
            if len(chosen) == missing:
                break
            if pos <= len(previous) + 96 or pos >= stop - 96:
                continue
            left, right = text[pos - 72 : pos], text[pos + width : pos + width + 72]
            if count(left + "\n" + right) == count(text[pos - 72 : pos + width + 72]) + 1:
                chosen.append((pos, width))
        edits.extend(chosen)
        body = _wrap(text[:stop], edits)
        prompt = head + body + tail
        ids = encode(prompt).ids
        _require(
            len(ids) == length and body.startswith(previous), f"Could not fit {book['id']} to {length} tokens"
        )
        _require(tokenizer.decode(ids, skip_special_tokens=False) == prompt, "Lossy tokenizer round trip")
        _require(
            ids[:2] == [0, 128803]
            and ids[-2:] == [128804, 128822]
            and all(3 <= i < 128000 for i in ids[2:-2]),
            "Unexpected special token",
        )
        previous = body
        yield length, prompt, ids


def _identity(metadata):
    return _sha(_json(metadata))


def release():
    """Resolve the checked-in release, never a 'latest' pointer in a shared directory."""
    meta = json.loads((HERE / "release.json").read_bytes())
    _require(
        meta["sources_sha256"] == _sha(_json(_books())) and meta["tokenizer_sha256"] == TOKENIZER,
        "Sources or tokenizer do not match this release",
    )
    return meta


def default_directory():
    return ROOT / _identity(release())


def snapshot_records():
    """Read the approved Decode identities without importing a model or accessing the site cache."""
    meta = release()
    path = HERE.parent / "v41_dspark_eval" / "snapshot_lock.json"
    lock = json.loads(path.read_bytes())
    _require(lock["format"] == "v41_dataset_snapshots_v1", "Unsupported Serving snapshot lock")
    records = lock["snapshots"]
    _require(set(records) == set(meta["contexts"]) == set(map(str, LENGTHS)), "Incomplete Serving lock")
    for length, row in records.items():
        _require(
            row["dataset_id"] == _identity(meta)
            and row["prompt_tokens"] == int(length)
            and row["prompt_sha256"] == meta["contexts"][length]["prompt_sha256"]
            and re.fullmatch("[0-9a-f]{32}", row["snapshot_id"])
            and re.fullmatch("[0-9a-f]{64}", row["checkpoint_identity"]),
            f"Wrong Serving snapshot for {length} tokens",
        )
    _require(len({r["checkpoint_identity"] for r in records.values()}) == 1, "Mixed checkpoints")
    _require(len({r["snapshot_id"] for r in records.values()}) == len(LENGTHS), "Repeated snapshot")
    return records


def _answer_lock():
    lock = json.loads((HERE.parent / "v41_dspark_eval" / "answer_snapshot.json").read_bytes())
    pairs = lock["expected_ids"]
    _require(lock["tokenizer_sha256"] == TOKENIZER and len(pairs) == 8
             and all(len(row) == 2 and all(type(i) is int and i >= 0 for i in row) for row in pairs)
             and len({row[0] for row in pairs}) == 8 and len({row[1] for row in pairs}) == 1,
             "Invalid digit and EOS reference")
    return lock


def expected_answer_ids():
    return _answer_lock()["expected_ids"]


def answer_snapshot():
    """The decoder must start at the final prompt ID, before the answer and EOS."""
    reference = snapshot_records()["131072"]
    record = _answer_lock()["snapshot"]
    _require(all(record[k] == reference[k] for k in (
        "dataset_id", "checkpoint_identity", "prompt_sha256", "prompt_tokens", "capture_pins",
        "serving_build", "model_source_identity",
    )) and re.fullmatch("[0-9a-f]{32}", record["snapshot_id"])
             and record["snapshot_id"] != reference["snapshot_id"], "Invalid answer snapshot")
    return record


def question_answers():
    release()
    return [item["answer"] for item in _books()]


def check_capture(row, length, *, producer=False):
    """Check measured identities against the release. The runtime separately verifies all KV files."""
    _require(type(length) is int and length in LENGTHS, "Unknown Serving context")
    expected = snapshot_records()[str(length)]
    keys = ("dataset_id", "prompt_sha256", "snapshot_id", "checkpoint_identity")
    if producer:
        keys += ("capture_pins", "serving_build", "model_source_identity")
    for key in keys:
        _require(row.get(key) == expected[key], f"Unapproved {key} for {length} tokens")


def _checked(path, digest, expected_size=None):
    _require(path.is_file() and not path.is_symlink(), f"Missing regular file {path.name}")
    if expected_size is not None:
        _require(path.stat().st_size == expected_size, f"Unexpected size for {path.name}")
    data = path.read_bytes()
    _require(_sha(data) == digest, f"Checksum mismatch for {path.name}")
    return data


def load(directory, length=131072):
    """Verify exact bytes, order and row hashes. Loading uses only the standard library."""
    _require(type(length) is int and length in LENGTHS, "Select 16384 or 131072 tokens")
    root = Path(directory)
    meta = release()
    manifest = _json(meta) + b"\n"
    _checked(root / "manifest.json", _sha(manifest), len(manifest))
    info = meta["contexts"][str(length)]
    binary = _checked(root / f"{length}.i32", info["prompt_sha256"], len(info["rows"]) * length * 4)
    prompts = [list(ids) for ids in struct.iter_unpack(f"<{length}i", binary)]
    books = _books()
    hashes = [_sha(_json(seq)) for seq in prompts]
    _require(len(prompts) == len(books) == len(set(hashes)), "Duplicate or incomplete prompt bank")
    for book, row, digest in zip(books, info["rows"], hashes, strict=True):
        _require(row["id"] == book["id"] and row["sha256"] == digest, "Reordered or modified prompt")
    return dict(
        dataset_id=_identity(meta),
        prompts=prompts,
        hashes=hashes,
        prompt_sha256=info["prompt_sha256"],
        tokenizer_sha256=TOKENIZER,
        questions=[b["question"] for b in books],
        answers=[b["answer"] for b in books],
    )


def verify(directory):
    """Check the readable snapshots as well as both token streams."""
    root = Path(directory)
    meta = release()
    for length in LENGTHS:
        load(root, length)
        for row in meta["contexts"][str(length)]["rows"]:
            _checked(root / str(length) / (row["id"] + ".txt"), row["text_sha256"])
    return _identity(meta)


def _generate(directory, tokenizer_path, sources):
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_str(_checked(tokenizer_path, TOKENIZER).decode("utf-8"))
    books = _books()
    contexts = {str(n): {"rows": []} for n in LENGTHS}
    for length in LENGTHS:
        (directory / str(length)).mkdir()
    for book in books:
        original = _read_book(book, sources)
        for length, prompt, ids in _fit(book, original, tokenizer):
            raw = prompt.encode("utf-8")
            (directory / str(length) / (book["id"] + ".txt")).write_bytes(raw)
            with (directory / f"{length}.i32").open("ab") as stream:
                stream.write(struct.pack(f"<{length}i", *ids))
            contexts[str(length)]["rows"].append(
                dict(id=book["id"], sha256=_sha(_json(ids)), text_sha256=_sha(raw))
            )
    for length in LENGTHS:
        contexts[str(length)]["prompt_sha256"] = _sha((directory / f"{length}.i32").read_bytes())
    meta = dict(
        format="v41-natural-v1",
        tokenizer_sha256=TOKENIZER,
        sources_sha256=_sha(_json(books)),
        contexts=contexts,
    )
    (directory / "manifest.json").write_bytes(_json(meta) + b"\n")
    return meta


def build(root, tokenizer_path, sources=None, *, shared=False):
    """Build once in a sibling directory, verify against the release, then publish atomically."""
    root = Path(root).resolve()
    if not root.exists():
        root.mkdir(parents=True, exist_ok=True)
        if shared:
            root.chmod(0o755)
    dest = root / _identity(release())
    if not dest.exists():
        with tempfile.TemporaryDirectory(prefix=".v41-natural-", dir=root) as tmp:
            stage = Path(tmp)
            meta = _generate(stage, Path(tokenizer_path), Path(sources) if sources is not None else None)
            _require(meta == release(), "Rebuilt prompts differ from the pinned release")
            verify(stage)
            if shared:
                for path in stage.rglob("*"):
                    path.chmod(0o755 if path.is_dir() else 0o644)
                stage.chmod(0o755)
            try:
                stage.rename(dest)
            except OSError:
                if not dest.is_dir():
                    raise
    _require(not dest.is_symlink(), "Dataset release directory cannot be a symlink")
    verify(dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    make = sub.add_parser("build", help="Build from pinned URLs or a verified local source archive")
    make.add_argument("--tokenizer", required=True, type=Path)
    make.add_argument("--sources", type=Path, help="Directory of pg<ID>.txt files")
    make.add_argument("--root", type=Path, required=True)
    make.add_argument("--shared", action="store_true", help="Set published files to 0644 and folders to 0755")
    check = sub.add_parser("verify", help="Check a release without network access")
    check.add_argument("directory", nargs="?", type=Path, default=None)
    args = parser.parse_args()
    if args.action == "build":
        print(build(args.root, args.tokenizer, args.sources, shared=args.shared))
    else:
        root = args.directory or default_directory()
        print(verify(root), root)


if __name__ == "__main__":
    main()
