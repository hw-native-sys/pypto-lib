# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Count MegaMoE dispatches within the five measured windows."""

import csv
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

from compare import atomic_text

with atomic_text(Path("deepinfer-megamoe.csv")) as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(
        [
            "tokens_per_rank",
            "rank",
            "round",
            "mega_gate_launches",
            "megamoe_launches",
            "megamoe_kernel_symbols",
            "encoder_rows",
            "consumer_rows",
            "encoder_summed_kernel_ms",
            "consumer_summed_kernel_ms",
        ]
    )
    for extent in [16384, 32768]:
        for rank in range(8):
            folder = Path("real-di") / f"real-{extent}"
            trace = json.loads((folder / f"prefill-rank{rank}.json").read_text(), parse_float=Decimal)
            if isinstance(trace, dict):
                trace = trace["traceEvents"]
            events = [
                (Decimal(e["ts"]), Decimal(e["dur"]), e)
                for e in trace
                if e.get("ph") == "X" and "ts" in e and "dur" in e
            ]
            windows = sorted(
                (start, start + dur)
                for start, dur, event in events
                if event.get("name") == "deepinfer:synthetic_prefill_step"
            )
            audit = json.loads((folder / f"prefill-rank{rank}.route-audit.json").read_text())
            counts = Counter(a["rows"] for a in audit if a["step"] == 1)
            encoder, consumer = sorted(counts, reverse=True)
            assert len(windows) == 5 and counts == {encoder: 20, consumer: 20}
            for step, (begin, end) in enumerate(windows, 1):
                kernels = sorted(
                    (ts, dur, event["name"])
                    for ts, dur, event in events
                    if begin <= ts <= ts + dur <= end
                    and (event.get("args") or {}).get("Task Type", "").startswith("KERNEL")
                )
                moe = [(ts, dur, name) for ts, dur, name in kernels if "mega_moe_impl" in name]
                gate = sum("mega_gate_impl" in name for _, _, name in kernels)
                symbols = len({name for _, _, name in moe})
                assert len(moe) == gate == 40 and symbols == 1
                subtotal = [sum(dur for _, dur, _ in group) / 1000 for group in (moe[:20], moe[20:])]
                writer.writerow([extent, rank, step, gate, len(moe), symbols, encoder, consumer, *subtotal])
