# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""First-layer TP8 Dense on the stream and peer windows of a Kimi pair."""

import ctypes as ct
import os
from pathlib import Path

import torch

from models.Kimi.megamoe.layer import DENSE, WIDTH, FeedForward
from models.Kimi.megamoe.ops import _check, _ptr, projection_ptrs
from models.Kimi.tp.transport import _channel_slices


_SHAPES = ((WIDTH, 2 * DENSE), (DENSE, WIDTH))
_TP = 8
_BLOCK = 512


class Dense:
    """Run TP gather, both projections, SiTU and TP reduction with one launch."""

    def __init__(self, pair, library=None):
        if getattr(pair, "world", 2) != 2 or pair.rank not in (0, 1):
            raise ValueError("First-layer Dense needs two physical ranks")
        if library is None:
            root = Path(__file__).resolve().parents[3]
            folder = Path(os.getenv("PYPTO_PROG_BUILD_DIR", root / "build_output"))
            library = folder / "Kimi" / "first_dense.so"
        self.pair = pair
        self.cores = pair.commit_workers // 2
        # Each channel needs a separate AIV0. The registered receive area
        # stores seven peer blocks. The local contribution stays on this rank.
        self.paths = pair.weights[:self.cores]
        self.limit = min(_BLOCK, pair.capacity // ((_TP - 1) * WIDTH * 2))
        if not self.paths or self.limit < 1:
            raise ValueError("Dense needs a TP channel and at least one row of peer storage")
        self.lib = ct.CDLL(str(library))
        self.lib.run_first_dense.restype = None

    def _cuts(self, size):
        """Pack the two byte offsets for up to three UB_CTP channels."""
        first, second, _ = _channel_slices(size, self.paths)
        return ct.c_uint64(first | (second << 32))

    def __call__(self, x, weights: FeedForward):
        """Return the local BF16 delta. Keep the pair and both packed projections live for replay."""
        p = self.pair
        if not p.handle or torch.npu.current_stream(p.device) != p.stream:
            raise RuntimeError("Use the pair's ordered stream for Dense")
        rows = x.size(0)
        if not 1 <= rows <= 3200:
            raise ValueError("Expected 1..3200 rows per rank")
        _check(x, (rows, WIDTH), torch.bfloat16, p.device)
        args = projection_ptrs(weights, _SHAPES, p.device)
        block = min(self.limit, rows)
        last = rows % block or block
        packet = WIDTH * 2 if weights.gate_up.scale is None else WIDTH + WIDTH // 32
        cuts = [self._cuts(count * width) for count in (block, last) for width in (packet, WIDTH * 2)]
        # Gate/Up reads the gathered rows. Down overwrites them with its
        # partial results. A second buffer lets adjacent blocks overlap.
        buffers = 1 if rows == block else 2
        scratch = x.new_empty((buffers, _TP * block, WIDTH))
        # Only the activated channels leave UB. Down reads the MX data and
        # exponent bytes consecutively or consumes BF16 directly.
        stride = 2 * DENSE if weights.down.scale is None else DENSE + DENSE // 32
        hidden = x.new_empty((_TP * block, stride), dtype=torch.uint8)
        out = torch.empty_like(x)
        self.lib.run_first_dense(
            ct.c_void_p(p.stream.npu_stream), p.context, _ptr(p.links), _ptr(p.incoming),
            _ptr(x), *args, _ptr(hidden), _ptr(scratch), _ptr(out),
            p.rank, rows, block, self.cores, len(self.paths), *cuts,
        )
        return out
