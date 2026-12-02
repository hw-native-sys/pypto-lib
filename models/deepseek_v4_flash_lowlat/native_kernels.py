# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Select named translation-unit sections from the model's native headers."""

import re
from pathlib import Path

_UNIT = re.compile(
    r"^#if defined\(LOWLAT_UNIT_([a-zA-Z_][a-zA-Z_0-9]*)\)\n(.*?)^#endif // LOWLAT_UNIT_\1\n",
    re.MULTILINE | re.DOTALL,
)
_NATIVE = Path(__file__).resolve().parent / "native"
ECHO_OPERATIONS = ("compact_roster", "marked_prefetch_attn_w", "marked_prefetch_attn_w_1",
                   "packed_spec_norm", "packed_spec_top6")


def select_units(source: str, names: tuple[str, ...]) -> str:
    """Emit the named sections in dependency order."""
    entries = tuple(_UNIT.finditer(source))
    if not entries:
        raise ValueError("Native kernel header has no named sections")
    units = {match[1]: match[2] for match in entries}
    if len(units) != len(entries):
        raise ValueError("Native kernel header has repeated section names")
    missing = set(names) - units.keys()
    if missing:
        raise ValueError(f"Unknown native kernel sections: {sorted(missing)}")
    header = source[:entries[0].start()]
    if any(source[left.end():right.start()].strip() for left, right in zip(entries, entries[1:])):
        raise ValueError("Unexpected source between native kernel sections")
    if source[entries[-1].end():].strip():
        raise ValueError("Unexpected source after native kernel sections")
    return header + "\n".join(units[name] for name in names)


def echo_sources() -> dict[str, str]:
    """Emit the five ECHO Vector translation units."""
    bundle = (_NATIVE / "echo" / "kernels.hpp").read_text(encoding="utf-8")
    return {f"kernels/aiv/{name}.cpp": select_units(bundle, (name,)) for name in ECHO_OPERATIONS}
