# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Checkpoint-scoped, copy-on-write cache for the offline DSpark weight packs."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import fcntl
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import tempfile

import torch

from scripts.v41_dspark_eval import data_io as io, public_cache
from scripts.v41_dspark_eval.data_io import LOG, ExpertTopology
from scripts.v41_dspark_eval.versions import pinned_sources


_SHARED = ("heads_and_engram", "backbone_layers", "draft_shared")
# Between 4c1cebcc and 5b9cb874 the Engram kernels changed, while
# pack_engram_projection, its layout constants, config and quant stayed identical.
_SHARED_4C1CEBCC = "5b747ae02c73a5ee994c2c7a1260e9c52e591f2758775585c4bebe7cf6928cdf"
_SHARED_5B9CB874 = "08f44696db56cd1bfe5c559bf0724565e51eb9567942bbd723d5b1cc0423b8aa"
# 5623019e removes only the standalone golden_index_query_fp4 reference
# from quant.py. It is outside the checkpoint packing path.
_SHARED_5623019E = "c7a28e62cbef7c52191916736f7efd46d838f2bf5158b6e56e8ea7539fdde243"
# In e269e776 only PREFILL_MAX_TOKENS changed among the packer inputs.
# Decode weights, logical expert mapping, quantization and layout are unchanged.
_SHARED_E269E776 = "146fb7d39b7c7df81722fcff21b35e83deb09eb28b68d0d2b4ad2512e9727e86"
_ROUTED_5623019E = "d8eb508ef970f0b501e337fa212ec1ac94fe2a916234cc00adea21833f4d9b1e"
_ROUTED_E269E776 = "a23721d247d081fae68c4babe890fd21adc3174e84630e9a7c129f5f9dce60ab"
# The new Engram row layout is assembled from checkpoint slices at upload.
# The cached projection, expert packing, and Decode topology are unchanged.
_SHARED_FEC02A5D = "ed76d3008890b6bf402744fd0dea5fa51477076ee31c243a61694223ba5b8196"
_ROUTED_FEC02A5D = "0e5ad304d04ac55cf46f0adc214301f6612bd5e6a15c9e777d261b542bd7b186"
# The tracked model adds a configurable draft count and launch bounds to
# the gate. These do not change checkpoint packing or the expert map.
_SHARED_687BDC51 = "4b1827e65ee4664f69ea09ba1bfb03b5f7a2c0c91d2a83310d31ba16a58b0230"
_ROUTED_687BDC51 = "3dc9e2321f82d06c6564bdc60438fd21a5fa4c1a40a5e153c9adfc5bfa109345"
# Gate implementation and disabled-EPLB placeholders changed. The routed
# checkpoint matrices, projection scales and expert order are unchanged.
_ROUTED_C987AF5C = "9947270cda8b3e6e183966511070c80d72cc25b78e3f547664bfe8e7364a0d7e"
_GENERATION = ".generation-"
_PACKERS = {
    False: (io.prepack_shared_backbone, io._pack_target_engram_weights),
    True: (io.prepack_routed_profile, io.build_eplb_placement, io.build_eplb_tables),
}


def _override(args, paths: dict):
    return getattr(args, "weight_cache_dir", None) or paths.get("weight_cache_dir") or os.getenv("V41_EVAL_WEIGHT_CACHE")


def public_weights(args, paths: dict, identity: str) -> Path | None:
    if _override(args, paths) or getattr(args, "prepacked_dir", None):
        return None
    root = public_cache.ROOT / "weights" / identity / "current"
    return root if (root / "shared_backbone/manifest.json").is_file() else None


def cache_path(args, paths: dict, model_dir: Path, workdir: Path, *, writing: bool = False) -> Path:
    """Keep explicit prepacked directories usable, including old work directories."""
    direct = getattr(args, "prepacked_dir", None)
    override = getattr(args, "weight_cache_dir", None)
    if direct:
        if override:
            raise ValueError("Choose either --prepacked-dir or --weight-cache-dir")
        directory = Path(direct).expanduser().absolute()
        if writing and directory.resolve().name.startswith(_GENERATION):
            raise ValueError("Use --weight-cache-dir to update managed weights")
        return public_cache.private_output(directory) if writing else directory
    configured = _override(args, paths)
    base = Path(os.getenv("XDG_CACHE_HOME") or "~/.cache") / "pypto-lib/v41_dspark_eval/weights"
    root = Path(configured or base).expanduser().resolve()
    current = root / io.checkpoint_identity(model_dir) / "current"
    if writing:
        return public_cache.private_output(current)
    if not configured and not current.exists():
        shared = public_weights(args, paths, current.parent.name)
        if shared:
            return shared
        legacy = workdir / "prepacked"
        if (legacy / "shared_backbone/manifest.json").is_file():
            return legacy
    return current


def logical_path(root: Path) -> Path:
    """Identify the checkpoint in result fingerprints independently of unrelated profile additions."""
    return root.parent / "current" if root.name.startswith(_GENERATION) else root


def _contract(routed: bool) -> dict:
    # PyPTO and simpler compile and upload these bytes. Neither packs them.
    # Keep the serving pin as its packers may also run on a different host.
    digest = hashlib.sha256()
    for function in (io.write_safetensors_streaming, *_PACKERS[routed]):
        digest.update(inspect.getsource(function).encode())
    lib = io.repo_root() / "models/deepseek_v4_1_flash"
    files = ("gate.py", "mega_moe.py") if routed else ("engram.py", "quant.py")
    for name in ("config.py", *files):
        digest.update(hashlib.sha256((lib / name).read_bytes()).digest())
    # Bump the ABI for format changes outside the packers and model files above.
    return dict(abi=1, layout=digest.hexdigest(), world_size=io.WORLD_SIZE, **pinned_sources("pypto_serving"))


def _compatible_contract(saved: object, current: dict, *, routed: bool) -> bool:
    """Accept the reviewed shared pack in one direction, retaining all other checks."""
    if saved == current:
        return True
    if routed:
        return (current["layout"] in (_ROUTED_E269E776, _ROUTED_FEC02A5D, _ROUTED_687BDC51,
                                      _ROUTED_C987AF5C)
                and saved == dict(current, layout=_ROUTED_5623019E))
    return (current["layout"] in (_SHARED_5B9CB874, _SHARED_5623019E, _SHARED_E269E776, _SHARED_FEC02A5D,
                                  _SHARED_687BDC51)
            and saved == dict(current, layout=_SHARED_4C1CEBCC))


def _record(path: Path) -> dict:
    """Check offsets and file identity without reading hundreds of GiB on each hit."""
    stat = path.stat()
    offset, header, f8 = io.read_safetensors_header(path)
    end = 0
    if not header or not isinstance(f8, dict) or not f8.keys() <= header.keys():
        raise ValueError(f"Invalid tensor header in {path}")
    for name, spec in sorted(header.items(), key=lambda pair: pair[1]["data_offsets"]):
        dtype = io.safetensors_entry_dtype(name, spec, f8)
        shape = spec["shape"]
        if any(type(d) is not int or d < 0 for d in shape) or (name in f8 and spec["dtype"] != "U8"):
            raise ValueError(f"Invalid tensor {name} in {path}")
        size = math.prod(shape) * dtype.itemsize
        if spec["data_offsets"] != [end, end + size]:
            raise ValueError(f"Invalid offsets for {name} in {path}")
        end += size
    if offset + end != stat.st_size:
        raise ValueError(f"Wrong file length for {path}")
    layout = hashlib.sha256(json.dumps([header, f8], sort_keys=True).encode()).hexdigest()
    return dict(size=stat.st_size, mtime_ns=stat.st_mtime_ns, inode=stat.st_ino, device=stat.st_dev, layout=layout)


def _directory(root: Path, topo: ExpertTopology | None) -> Path:
    return root / "routed" / topo.weight_profile if topo else root / "shared_backbone"


def _names(topo: ExpertTopology | None) -> list[str]:
    stems = [f"rank{i}" for i in range(io.WORLD_SIZE)] if topo else _SHARED
    return [name + ".safetensors" for name in stems]


def _inspect(folder: Path, model_dir: Path, identity: str, topo: ExpertTopology | None,
             *, legacy: bool = False) -> tuple[set[str], bool]:
    """Return reusable shards and completeness. A contract miss invalidates all shards."""
    try:
        manifest = io.load_json(folder / "manifest.json")
        if (not isinstance(manifest, dict) or manifest.get("model_dir") != str(model_dir.resolve())
                or manifest.get("checkpoint_identity") != identity
                or manifest.get("num_layers") != io.N_TARGET_LAYERS
                or manifest.get("num_draft_layers") != io.N_DRAFT_LAYERS):
            return set(), False
        if topo:
            if not io._matches_routed_profile(manifest, topo):
                return set(), False
        elif manifest.get("format") != "v41_dspark_shared_backbone_v1":
            return set(), False
        saved = manifest.get("cache")
        if saved is None and legacy and io._matches_checkpoint(manifest, model_dir, identity):
            records = None
        else:
            if not isinstance(saved, dict) or not _compatible_contract(
                saved.get("contract"), _contract(bool(topo)), routed=bool(topo)
            ):
                return set(), False
            records = saved["files"]
            if not isinstance(records, dict):
                return set(), False
    except (OSError, ValueError, KeyError):
        return set(), False

    names = _names(topo)
    valid = set()
    layouts = set()
    for name in names:
        try:
            record = _record(folder / name)
            if records is None or record == records.get(name):
                valid.add(name)
                layouts.add(record["layout"])
        except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError):
            continue
    if topo and len(layouts) > 1:
        return set(), False
    complete = len(valid) == len(names)
    if complete and topo and topo.eplb:
        try:
            io._load_eplb_tables(folder, topo)
        except Exception as exc:
            # torch.load may raise a variety of errors for interrupted writes.
            LOG.detail("PREPACK", LOG.text("映射表校验失败  ", "Invalid EPLB tables  ") + str(exc))
            complete = False
    return valid, complete


def validate_profile(root: Path, model_dir: Path, identity: str, topo: ExpertTopology | None) -> None:
    folder = _directory(root, topo)
    if not (folder / "manifest.json").is_file():
        raise FileNotFoundError(f"Missing weight profile {folder}. Run prepare without --skip-prepack.")
    _, ready = _inspect(folder, model_dir, identity, topo, legacy=not root.resolve().name.startswith(_GENERATION))
    if not ready:
        raise ValueError(f"Incompatible or incomplete weights in {folder}. Run prepare with the selected pins.")


def _stamp(folder: Path, topo: ExpertTopology | None, contract: dict) -> None:
    manifest = io.load_json(folder / "manifest.json")
    manifest["cache"] = {
        "contract": contract, "files": {name: _record(folder / name) for name in _names(topo)},
        "producer": pinned_sources("pypto_lib", "pypto_serving", "pypto", "simpler"),
    }
    io.save_json(folder / "manifest.json", manifest)


@contextmanager
def _locked(directory: Path, operation: int):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, operation)
        yield
    finally:
        os.close(fd)


def _retire(current: Path) -> None:
    """Called under the writer lock. Readers pin their generation via a directory lock."""
    active = current.resolve()
    for path in current.parent.glob(_GENERATION + "*"):
        if path != active and path.is_dir() and not path.is_symlink():
            try:
                with _locked(path, fcntl.LOCK_EX | fcntl.LOCK_NB):
                    shutil.rmtree(path)
            except BlockingIOError:
                pass


@contextmanager
def read_weights(current: Path):
    """Keep the exact same tree available to all workers until their parent exits."""
    while True:
        root = current.resolve()
        if not root.name.startswith(_GENERATION):
            yield root
            return
        try:
            fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
        except FileNotFoundError:
            if current.resolve() == root:
                raise
            continue
        try:
            fcntl.flock(fd, fcntl.LOCK_SH)
            if current.resolve() == root and root.is_dir():
                yield root
                return
        finally:
            os.close(fd)


def _copy_pack(src: str, dst: str) -> None:
    # Large payloads are immutable. The writer replaces them with fresh inodes.
    if src.endswith(".safetensors"):
        os.link(src, dst)
    else:
        shutil.copy2(src, dst)


def _reference_profile(src: Path, dst: Path, files: set[str], *, include_tables: bool) -> None:
    # A private generation can span filesystems. Keep manifests and tables
    # private so a later repair can only replace links to immutable payloads.
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for name in files:
        (dst / name).symlink_to(src / name)
    shutil.copyfile(src / "manifest.json", dst / "manifest.json")
    if include_tables:
        shutil.copyfile(src / "eplb_tables.pt", dst / "eplb_tables.pt")


def prepare_cached_weights(
    model_dir: Path, current: Path, profiles: list[ExpertTopology], *,
    force: bool = False, readers: ExitStack | None = None, public: Path | None = None,
) -> Path:
    """Serialize builders per checkpoint and atomically publish complete generations."""
    entry = public_cache.private_output(current).parent
    entry.mkdir(parents=True, exist_ok=True, mode=0o700)
    t = LOG.text
    LOG.info("PREPACK", t("核验共享权重缓存，同一模型的打包任务将排队。", "Checking shared weights. Concurrent builders wait here."))
    with _locked(entry, fcntl.LOCK_EX):
        if current.exists() and (not current.is_symlink() or current.resolve().parent != entry
                                 or not current.resolve().name.startswith(_GENERATION)):
            raise ValueError(f"Unexpected managed cache directory: {current}")
        selected = _update(model_dir, current, profiles, force, None if force else public)
        # Pin run's selection before releasing the writer lock, including during compilation.
        return readers.enter_context(read_weights(selected)) if readers is not None else selected


def _update(model_dir: Path, current: Path, profiles: list[ExpertTopology], force: bool,
            public: Path | None) -> Path:
    entry = current.parent
    t = LOG.text
    identity = io.checkpoint_identity(model_dir)
    if identity != entry.name:
        raise ValueError("Checkpoint changed before weight preparation")
    _retire(current)
    previous = current.resolve()
    profiles = list(dict.fromkeys(io.backing_topology(topo) for topo in profiles))
    references = {}
    pending = []
    for topo in [None, *profiles]:
        folder = _directory(previous, topo)
        valid, ready = (set(), False) if force else _inspect(folder, model_dir, identity, topo)
        if ready:
            LOG.info("PREPACK", t("复用已核验的权重  ", "Reusing verified weights  ") + folder.name)
            continue
        if public:
            source = _directory(public, topo)
            files, complete = _inspect(source, model_dir, identity, topo)
            # Keep a single source per profile. Even an incomplete routed
            # profile may save most of a large pack when repairing one rank.
            if complete or (topo and len(files) > len(valid)):
                references[topo] = (source, files, complete)
                LOG.info("PREPACK", t("复用公共权重  ", "Using site weights  ") + str(source))
                if complete:
                    continue
                valid = files
        pending.append((topo, valid, _contract(bool(topo))))
    if not pending and not references:
        return current
    if public and not pending and not current.exists():
        return public

    stage = Path(tempfile.mkdtemp(dir=entry, prefix=_GENERATION))
    link = entry / ".next"
    try:
        if previous.is_dir():
            shutil.copytree(previous, stage, copy_function=_copy_pack, dirs_exist_ok=True, symlinks=True)
        for topo, (source, files, complete) in references.items():
            _reference_profile(source, _directory(stage, topo), files, include_tables=bool(complete and topo and topo.eplb))
        layers = dict(num_layers=io.N_TARGET_LAYERS, num_draft_layers=io.N_DRAFT_LAYERS)
        for topo, valid, contract in pending:
            folder = _directory(stage, topo)
            LOG.info("PREPACK", t("生成或更新权重  ", "Building or refreshing weights  ") + folder.name)
            if topo is None:
                io.prepack_shared_backbone(model_dir, stage, force=True, **layers)
            elif len(valid) == io.WORLD_SIZE:
                LOG.info("PREPACK", t("单独恢复 EPLB 映射表", "Restoring only the EPLB tables"))
                torch.save(io.build_eplb_tables(topo, **layers), folder / "eplb_tables.pt")
            else:
                reuse = frozenset(i for i, name in enumerate(_names(topo)) if name in valid)
                if reuse:
                    LOG.info("PREPACK", t("保留已核验的分片  ", "Keeping verified ranks  ") + str(sorted(reuse)))
                io.prepack_routed_profile(model_dir, stage, topo, force=True, reuse_ranks=reuse, **layers)
            _stamp(folder, topo, contract)
        if identity != io.checkpoint_identity(model_dir):
            raise ValueError("Checkpoint changed during weight preparation")
        for topo in [None, *profiles]:
            validate_profile(stage, model_dir, identity, topo)
        link.unlink(missing_ok=True)
        link.symlink_to(stage.name, target_is_directory=True)
        link.replace(current)
        LOG.info("PREPACK", t("共享权重缓存已更新  ", "Shared weights published  ") + str(current))
        return current
    finally:
        link.unlink(missing_ok=True)
        _retire(current)


def test_weight_cache() -> None:
    """Exercise publication and repair with small CPU tensors, without a serving checkout."""
    from contextlib import redirect_stdout
    from dataclasses import asdict
    from io import StringIO
    from types import SimpleNamespace
    from unittest import TestCase
    from unittest.mock import patch

    check = TestCase()
    old = dict(_contract(False), layout=_SHARED_4C1CEBCC)
    new = dict(old, layout=_SHARED_5B9CB874)
    reviewed = dict(old, layout=_SHARED_5623019E)
    assert _compatible_contract(old, reviewed, routed=False)
    assert not _compatible_contract(old, reviewed, routed=True)
    assert not _compatible_contract(reviewed, old, routed=False)
    assert not _compatible_contract(old, dict(reviewed, abi=2), routed=False)
    assert _compatible_contract(old, new, routed=False)
    assert not _compatible_contract(old, new, routed=True)
    assert not _compatible_contract(new, old, routed=False)
    for field in ("abi", "world_size", "pypto_serving", "layout"):
        assert not _compatible_contract(old, {**new, field: "changed"}, routed=False)
        assert not _compatible_contract({**old, field: "changed"}, new, routed=False)
    topo = io.resolve_expert_topology(64, True)
    writes = []

    def pack(model, stage, profile=None, *, force, reuse_ranks=(), **layers):
        folder = _directory(stage, profile)
        data = {"format": "v41_dspark_shared_backbone_v1"}
        if profile:
            data.update(asdict(profile), format="v41_dspark_routed_profile_v1", weight_profile=profile.weight_profile)
            folder.mkdir(parents=True, exist_ok=True)
            torch.save(io.build_eplb_tables(profile, **layers), folder / "eplb_tables.pt")
        for i, name in enumerate(_names(profile)):
            if i not in reuse_ranks:
                writes.append(name)
                io.write_safetensors_streaming(folder / name, {"v": torch.tensor([i])})
        io.save_json(folder / "manifest.json", dict(
            data, **layers, model_dir=str(model), checkpoint_identity=io.checkpoint_identity(model),
        ))

    with (
        tempfile.TemporaryDirectory() as tmp, redirect_stdout(StringIO()), patch.dict(os.environ),
        patch.object(io, "prepack_shared_backbone", pack), patch.object(io, "prepack_routed_profile", pack),
    ):
        root = Path(tmp).resolve()
        model = root / "checkpoint"
        model.mkdir()
        args = SimpleNamespace(weight_cache_dir=root / "weights")
        current = cache_path(args, {}, model, root / "first")
        assert current == cache_path(args, {}, model, root / "second")
        pins = pinned_sources("pypto_lib", "pypto", "simpler", "pypto_serving")
        with ExitStack() as readers:
            first = prepare_cached_weights(model, current, [topo], readers=readers)
            assert writes == _names(None) + _names(topo)
            writes.clear()
            for name in ("pypto_lib", "pypto", "simpler"):
                pins[name] = "1" * 40
                os.environ["V41_EVAL_PINS"] = json.dumps(pins)
                prepare_cached_weights(model, current, [topo])
                io.validate_prepacked_model(first, model, topo)
                assert not writes and current.resolve() == first
            with patch.object(io, "prepack_routed_profile", side_effect=RuntimeError("interrupted")):
                with check.assertRaisesRegex(RuntimeError, "interrupted"):
                    prepare_cached_weights(model, current, [topo], force=True)
            assert current.resolve() == first
            io.validate_prepacked_model(first, model, topo)
            pins["pypto_serving"] = "2" * 40
            os.environ["V41_EVAL_PINS"] = json.dumps(pins)
            with check.assertRaises(ValueError):
                io.validate_prepacked_model(first, model, topo)
            writes.clear()
            prepare_cached_weights(model, current, [topo])
            assert writes == _names(None) + _names(topo)
            assert first != current.resolve() and first.is_dir()
        folder = _directory(current, topo)
        writes.clear()
        (folder / "rank3.safetensors").write_bytes(b"truncated")
        with check.assertRaises(ValueError):
            io.validate_prepacked_model(current.resolve(), model, topo)
        prepare_cached_weights(model, current, [topo])
        assert not first.exists() and writes == ["rank3.safetensors"]
        writes.clear()
        (folder / "eplb_tables.pt").unlink()
        prepare_cached_weights(model, current, [topo])
        assert not writes
        io.validate_prepacked_model(current.resolve(), model, topo)
        with patch.object(public_cache, "ROOT", root):
            os.environ.pop("V41_EVAL_WEIGHT_CACHE", None)
            os.environ["XDG_CACHE_HOME"] = str(root / "xdg")
            auto = SimpleNamespace()
            identity = current.parent.name
            assert public_weights(auto, {}, identity) == current
            assert public_weights(args, {}, identity) is None
            assert cache_path(auto, {}, model, root) == current
            with check.assertRaisesRegex(ValueError, "read-only"):
                cache_path(args, {}, model, root, writing=True)
        with patch.object(public_cache, "ROOT", root / "weights"):
            private = root / "private" / identity / "current"
            public = current.resolve()
            assert prepare_cached_weights(model, private, [topo], public=public) == public
            assert not writes and not private.exists()
            other = io.resolve_expert_topology(32, True)
            prepare_cached_weights(model, private, [topo, other], public=public)
            assert writes == _names(other)
            shard = _directory(private, topo) / _names(topo)[0]
            assert shard.is_symlink() and shard.samefile(_directory(public, topo) / shard.name)
            prepare_cached_weights(model, private, [other], force=True, public=public)
            assert shard.is_symlink()
            prepare_cached_weights(model, private, [topo], force=True, public=public)
            assert not shard.is_symlink()
            io.validate_prepacked_model(public, model, topo)
            missing = _directory(public, topo) / "rank3.safetensors"
            missing.unlink()
            writes.clear()
            repaired = root / "repair" / identity / "current"
            prepare_cached_weights(model, repaired, [topo], public=public)
            assert writes == [missing.name] and not missing.exists()
            io.validate_prepacked_model(repaired, model, topo)
        (model / "config.json").write_text("{}")
        assert cache_path(args, {}, model, root) != current
        with check.assertRaises(ValueError):
            io.validate_prepacked_model(current.resolve(), model, topo)
