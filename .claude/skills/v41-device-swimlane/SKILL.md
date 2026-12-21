---
name: v41-device-swimlane
description: Only on explicit invocation of $v41-device-swimlane or /v41-device-swimlane, produce device AIC/AIV swimlanes for a PR 2198 throughput, lowlat or prefill case. Never select for routine performance tests, Host traces or daily reports.
disable-model-invocation: true
---

# V4.1 device swimlane

Require an explicit invocation in the current request. Scope it to the
requested cases and return the figures with the results. Keep the normal
performance command, inputs, sample counts, caches and daily jobs unchanged.
If the user also wants benchmark numbers, use a separate uninstrumented
run or matching validated results. Keep diagnostic output private.

Examples of explicit invocations

- `$v41-device-swimlane throughput EP64 B64`
- `$v41-device-swimlane lowlat 128K`
- `$v41-device-swimlane prefill 4096`

## Decode

1. From the PR driver root, use the prepared [throughput](../../../scripts/v41_dspark_eval/README.md)
   or [lowlat](../../../scripts/v41_lowlat_eval/README.md) environment, version
   lock, checkpoint, artifacts and snapshot for the requested case. Match the
   original routing, EPLB, acceptance and warmup. Batch is per physical card.
   For lowlat match the prompt length and request in `plan.json` to a zero-based
   case index. Split sweeps into one process and fresh absolute `OUT` per case.
2. Prepare on CPU. On a shared host submit only the capture command via
   `task-submit --device auto --device-num 8` with the prepared environment,
   working directory and host time limits. Expand `TASK_DEVICE` inside the
   allocation. On a dedicated host set it to the eight assigned device IDs.
   Use the applicable command below inside the job, substituting the requested
   case and any other matching `perf` options. Preserve the job log and wait
   for success before rendering.

```bash
S=.claude/skills/v41-device-swimlane/scripts
python "$S/capture.py" throughput "$OUT" --config "$CFG" --ep-mode 64 --batches 64
# For a lowlat case instead
python "$S/capture.py" lowlat "$OUT" --workdir "$LL_WORK" --cases "$INDEX"
```

The helper runs the suite's checks on a fresh replay. It leaves the L3
`enable_chip_swimlane` setting at zero because the two-pass path would
advance mutable KV twice. It enables level 1 and dependency collection on
one native call after warmup. Never remove the single-dispatch guard or
reuse a perf result with `--resume`. Exclude all timings in `diagnostic/`
from performance reports. Once the allocation ends, run on CPU in the
same environment with the matching Simpler tools on `PYTHONPATH`.

```bash
python "$S/render.py" decode "$OUT"
```

## Prefill

The [prefill replay](../../../scripts/v41_prefill_eval/README.md) already
collects the raw records required for its device-span metric and restores
cache state between passes. Use a completed PyPTO replay with its DFX
session still present. If necessary run the suite's preparation, capture
and replay stages first. Its driver submits its own jobs. Before cleanup,
use that run's trusted environment to render the requested token count
per card to a new private directory on CPU.

```bash
S=.claude/skills/v41-device-swimlane/scripts
source "$WORK/resolved.sh"
"$PREFILL_PTO_PYTHON" "$S/render.py" prefill "$WORK" 4096 "$OUT"
```

## Return the result

Include `OUT/report.md`, the selected SVG inline or as a direct link,
`OUT/device.perfetto.json` and the raw record links. State the case,
rank, physical device, capture level and checks performed. Decode shows
the shortest rank span. Prefill follows the suite's median of round
maxima. Each SVG starts at that rank's first device task. Avoid inferring
cross-rank skew from those origins. On failure report the log and missing
or invalid capture. A Host timeline cannot substitute for device tasks.
