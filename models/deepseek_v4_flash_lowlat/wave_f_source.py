# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Wave F device sources and dispatch contracts for the native builder.

The native builder resolves operation names to generated FIDs. It retains the
Drafter projection's existing AIV epilogue and selects the NZ Cube together
with packed resident weights. The Markov helper replaces the five score and
five exchange launches after embedding initialization.
"""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from . import resident_layouts
from .markov import persistent
from .native_kernels import select_units

SOURCE_DIR = Path(__file__).resolve().parent / "native" / "wave_f"
PROJECTION_TILES = resident_layouts.DRAFTER_MAIN_SHAPE[0] // resident_layouts.DRAFTER_N_TILE


@dataclass(frozen=True)
class Kernel:
    operation: str
    source: str
    core: str
    directions: tuple[str, ...]
    blocks: int
    scalars: int = 0

    @property
    def output_path(self) -> str:
        return f"kernels/{self.core}/{self.operation}.cpp"


# A shared MIX launch uses the same directions on its Cube and Vector entries.
GATE_ARGS = ("INOUT", "INOUT", "IN", "IN", "IN", "IN")
MARKOV_ARGS = ("INOUT", "IN", "IN", "INOUT", "INOUT", "IN", "INOUT", "INOUT", "INOUT", "IN")
WAVE_F_KERNELS = (
    Kernel("history_ring_unpack", "history_unpack.cpp", "aiv", ("IN", "IN", "INOUT"), 32),
    # The non-gang projection queues 32 logical tiles over the available Cubes.
    Kernel("dspark_main_proj_aic", "main_projection_nz.cpp", "aic", ("INOUT", "IN", "IN", "INOUT"), PROJECTION_TILES),
    Kernel("dspark_gather_kv", "gather_kv.cpp", "aiv", ("IN", "INOUT", "IN", "IN"), 24),
    Kernel("draft_tp8_gate_up_channel_shards_aic", "gate_aic.cpp", "aic", GATE_ARGS, 24),
    Kernel("draft_tp8_gate_up_channel_shards_aiv", "gate_aiv.cpp", "aiv", GATE_ARGS, 24),
    Kernel("markov_shard_bias_argmax_aic", "markov_aic.cpp", "aic", MARKOV_ARGS, persistent.BLOCKS, 6),
    Kernel("markov_shard_bias_argmax_aiv", "markov_aiv.cpp", "aiv", MARKOV_ARGS, persistent.BLOCKS, 6),
    Kernel("lm_head_combine_gather", "lm_gather.cpp", "aiv", ("IN", "INOUT", "INOUT", "INOUT"), 24, 1),
    Kernel("commit_target_features_to_history", "commit_history.cpp", "aiv", ("IN", "IN", "INOUT"), 48),
    Kernel("draft_tp8_commit_peer_history", "commit_peer_history.cpp", "aiv", ("IN", "IN", "IN", "INOUT"), 48, 1),
)
EOS_KERNELS = (
    Kernel("s6_publish_next_state_eos", "publish_eos_state.cpp", "aiv",
           ("IN", "IN", "INOUT", "INOUT", "INOUT", "IN"), 1, 3),
    Kernel("s6_finalize_next_state_eos", "finalize_eos_state.cpp", "aiv", ("IN", "INOUT", "INOUT"), 1, 1),
)


def kernels(*, eos: bool = False) -> tuple[Kernel, ...]:
    """Return the source registration table with operation names instead of FIDs."""
    return WAVE_F_KERNELS + (EOS_KERNELS if eos else ())


def sources(*, eos: bool = False) -> dict[str, str]:
    """Assemble standalone kernels and orchestration helpers for a generated leaf."""
    headers = ("dispatch.hpp", "multicycle.hpp", "request_carry.hpp")
    files = {f"orchestration/{name}": (SOURCE_DIR / name).read_text() for name in headers}
    bundle = (SOURCE_DIR / "kernels.hpp").read_text(encoding="utf-8")
    gate_up = select_units(bundle, ("gate_up",))
    for kernel in kernels(eos=eos):
        section = kernel.source.removesuffix(".cpp")
        source = select_units(bundle, (section,))
        files[kernel.output_path] = source.replace('#include "gate_up.inc"\n', gate_up)
    return files


def fingerprint(*, eos: bool = False) -> str:
    """Key generated artifacts by all selected native source and dispatch contracts."""
    digest = sha256(Path(__file__).read_bytes())
    digest.update(Path(persistent.__file__).read_bytes())
    digest.update(Path(resident_layouts.__file__).read_bytes())
    for name, source in sources(eos=eos).items():
        digest.update(name.encode() + b"\0" + source.encode() + b"\0")
    return digest.hexdigest()
