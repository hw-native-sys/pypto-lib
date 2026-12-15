# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select the runnable kernel files CI must exercise.

Given a list of changed files on stdin, decide
which runnable scripts CI should execute. A "runnable" file is one that has a
`__main__` guard — the harness invokes it as `python <file> -p <platform>`.

Selection rules
---------------
1. A changed file under ``models/`` or ``examples/`` pulls in itself and every file
   that (transitively) imports it. Model kernels are split across many sibling
   modules (``config``, ``rmsnorm``, ``qkv_proj_rope`` …) and a leaf change can
   break any downstream kernel, so we walk the reverse-import graph and run
   every runnable dependent. The same import graph covers example helpers.
2. Any runtime-affecting change **outside** ``models/`` and ``examples/``
   selects *all* runnable ``examples/`` files as a smoke test. Documentation and documentation-only
   control files are explicitly exempt because they cannot change generated
   kernels or runtime behavior. Unknown paths remain runtime-affecting so the
   safe default is still the full smoke suite.

Platform ownership comes from ``.github/ci_platforms.json``. Directory rules
use the longest matching prefix; an unmapped source directory is an error.
Runnable entries have a script guard and a platform CLI or a validation entry
that delegates argument parsing. Golden-only helpers and checkpoint-specific drivers are excluded.
Simulator selection additionally excludes ``# ci: no-sim`` entries.

Resolve sibling, package-relative and repository-rooted imports without
executing model code. Changed paths include both sides of a rename.

The selected, deduplicated, sorted file list is printed space-separated on a
single line to stdout.
"""

from __future__ import annotations

import argparse
import ast
from importlib.util import resolve_name
import json
import os
import re
from pathlib import Path
import sys
from collections import defaultdict

# Directories whose .py files participate in the bare-name sibling-import graph.
SOURCE_ROOTS = ("examples", "models")
SOURCE_PREFIXES = tuple(root + "/" for root in SOURCE_ROOTS)

PLATFORM_CONFIG = Path(__file__).resolve().parents[1] / "ci_platforms.json"


def platforms_for(path):
    """Resolve platform families without importing model configuration."""
    rules = json.loads(PLATFORM_CONFIG.read_text())
    matches = [prefix for prefix in rules if path.startswith(prefix)]
    if not matches:
        raise ValueError(f"No CI platform rule for {path}")
    return rules[max(matches, key=len)]


def supports_platform(path, platform):
    family = platform.removesuffix("sim")
    return family in platforms_for(path) and not (
        platform.endswith("sim")
        and re.search(r"^#\s*ci:\s*no-sim\b", _read(path), re.MULTILINE)
    )


def all_entries(platform, root=None):
    return sorted(path for path in _iter_source_files()
                  if (root is None or path.startswith(root + "/"))
                  and _has_main(path) and supports_platform(path, platform))


# Paths that can change documentation or repository guidance but cannot change
# generated kernels or runtime behavior. Keep this list explicit: an unknown
# path must continue to select the full examples suite.
NON_RUNTIME_FILES = {
    ".gitignore",
    ".pre-commit-config.yaml",
    "AGENTS.md",
    "README.md",
    "mkdocs.yml",
    ".github/ISSUE_TEMPLATE/bug_report.yml",
    ".github/workflows/docs.yml",
    "tests/lint/test_device_ci.py",
    "tests/lint/check_docs_nav.py",
    "tests/lint/check_english_only.py",
    "tests/lint/check_public_docs.py",
}
NON_RUNTIME_PREFIXES = (
    "docs/",
    "tests/docs/",
)

def _iter_source_files():
    for root in SOURCE_ROOTS:
        for dirpath, _, files in os.walk(root):
            for name in files:
                if name.endswith(".py") and not name.endswith("_draft.py"):
                    yield os.path.join(dirpath, name)


def _read(path):
    return Path(path).read_text(encoding="utf-8")


def _root_names():
    """Top-level names importable from the repository root.

    A sibling file cannot be the target of a bare import whose name also exists
    at the root: these scripts put the repository root ahead of their own
    directory on ``sys.path``, so the root entry wins. ``from golden import ...``
    next to a ``models/pkg/golden.py`` is the live instance of that shadowing.
    """
    names = set()
    for entry in os.listdir("."):
        if entry.endswith(".py"):
            names.add(entry[: -len(".py")])
        elif os.path.isfile(os.path.join(entry, "__init__.py")):
            names.add(entry)
    return names


def _imports(tree, package):
    """A from-import may reference the module itself or one of its submodules."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names if alias.name != "*")
        elif isinstance(node, ast.ImportFrom):
            module = resolve_name("." * node.level + (node.module or ""), package)
            yield module
            yield from (f"{module}.{alias.name}" for alias in node.names if alias.name != "*")
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
              and node.func.attr == "import_module" and node.args):
            name = node.args[0]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                yield resolve_name(name.value, package)
            else:
                # A computed module name can select any sibling in the model.
                yield package + ".*"


def has_platform_cli(path):
    """Recognize the platform argument required by the generic script runners."""
    try:
        tree = ast.parse(_read(path))
    except SyntaxError:
        return False
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_argument"
        and any(isinstance(arg, ast.Constant) and arg.value == "--platform" for arg in node.args)
        for node in ast.walk(tree)
    )


def _has_main(path):
    source = _read(path)
    script_guard = "__main__" in source or "if __name__ == _SCRIPT_ENTRY_POINT:" in source
    return script_guard and (has_platform_cli(path) or bool(
        re.search(r"^def validate\(", source, re.MULTILINE)
    ))


def build_reverse_graph(changed=()):
    """Keep deleted paths resolvable for importers that still reference them."""
    files = set(_iter_source_files())
    targets = files.union(changed)
    shadowed = _root_names()
    reverse = defaultdict(set)
    for path in files:
        directory = os.path.dirname(path)
        package = directory.replace("/", ".")
        tree = ast.parse(_read(path), filename=path)
        for name in set(_imports(tree, package)):
            if name == package + ".*":
                for target in targets:
                    if target.startswith(directory + "/") and target != path:
                        reverse[target].add(path)
                continue
            head = name.partition(".")[0]
            if head not in SOURCE_ROOTS:
                if head in shadowed:
                    continue
                name = f"{package}.{name}"
            module = name.replace(".", "/")
            while module:
                for target in (module + ".py", module + "/__init__.py"):
                    if target in targets and target != path:
                        reverse[target].add(path)
                module = os.path.dirname(module)
    return reverse


def closure(seeds, reverse):
    """All files reachable from ``seeds`` by following reverse-import edges."""
    seen = set()
    stack = list(seeds)
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        stack.extend(reverse.get(cur, ()))
    return seen


def _is_non_runtime_path(path):
    if path in NON_RUNTIME_FILES or path.startswith(NON_RUNTIME_PREFIXES):
        return True
    return path.endswith(".md") and path.startswith((".claude/", ".agents/"))


def has_runtime_impact(changed):
    """Whether the change set can affect generated kernels or runtime behavior."""
    return any(path and not _is_non_runtime_path(path) for path in changed)


def select_runnable(changed, platform="a2a3"):
    """Select affected entries, then filter by directory platform ownership."""
    changed = [path for path in changed if path]
    seeds = [path for path in changed if path.startswith(SOURCE_PREFIXES)
             and path.endswith(".py") and not path.endswith("_draft.py")]
    selected = closure(seeds, build_reverse_graph(seeds)) if seeds else set()
    for path in changed:
        if path.startswith(SOURCE_PREFIXES) and path.endswith("/conftest.py"):
            selected.update(f for f in _iter_source_files()
                            if f.startswith(os.path.dirname(path) + "/"))
    if any(not path.startswith(SOURCE_PREFIXES) and not _is_non_runtime_path(path) for path in changed):
        selected.update(f for f in _iter_source_files() if f.startswith("examples/"))
    return sorted(f for f in selected if os.path.isfile(f) and _has_main(f)
                  and supports_platform(f, platform))


def select_a5(changed):
    return select_runnable(changed, "a5")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-impact", action="store_true")
    parser.add_argument("--a5-entries", action="store_true")
    parser.add_argument("--platform", choices=("a2a3", "a2a3sim", "a5", "a5sim"), default="a2a3")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--root", choices=SOURCE_ROOTS)
    parser.add_argument("--filter", action="store_true", help="filter supplied entry paths by platform")
    args = parser.parse_args()
    changed = [line.strip() for line in sys.stdin if line.strip()] if not args.all else []
    platform = "a5" if args.a5_entries else args.platform
    if args.runtime_impact:
        print("true" if has_runtime_impact(changed) else "false")
        return
    if args.all:
        selected = all_entries(platform, args.root)
    elif args.filter:
        selected = [path for path in changed if supports_platform(path, platform)]
    else:
        selected = select_runnable(changed, platform)
    print(" ".join(selected))


if __name__ == "__main__":
    main()
