# DeepSeek V4.1 Flash evaluation

Choose the suite by the model entry being measured. Each one owns its command line, work directory, model layout, runtime session, tests and reports.

| | [Throughput](v41_dspark_eval/README.md) | [Single-request latency](v41_lowlat_eval/README.md) |
|---|---|---|
| Model under `models/` | `deepseek_v4_1_flash` | `deepseek_v4_1_flash_lowlat` |
| Command | `python scripts/v41_dspark_eval/eval.py` | `python scripts/v41_lowlat_eval/eval.py` |
| Workload | Requests per card, native or equivalent EP | One request shared by eight TP ranks |
| Draft width | 3 | 7 |
| Performance | Controlled acceptance and per-card throughput | Five tokens per steady step at 16K and 128K, step latency and time per output token |
| Weight format | Shared backbone and EP expert banks | Native rank-major TP8 checkpoint pack |

[Whole-model prefill](v41_prefill_eval/README.md) runs a separate eight-card
EP8 sweep at 128K. It captures real DeepInfer inputs and replays 2K, 4K,
8K, 16K and 32K new tokens per card. Run
`python scripts/v41_prefill_eval/eval.py --help` for its standalone CLI.
The prefill scheduler resolves its own versions and updates a separate PR comment.

Lowlat has its own [Simpler pin](v41_lowlat_eval/README.md#lowlat-simpler-pin).
Keep the two toolchain environments separate when their revisions differ.

The serving capture is a read-only input to the latency suite. The latency converter restores one request at a time and builds its own KV, sampling and draft state. Keep the prepared programs, weights and result files in separate directories. A throughput report cannot be replayed as a latency measurement.

## Optional shared natural inputs

The [natural prompt bank](v41_dataset/README.md) provides eight distinct
book excerpts with matched 16K and 128K questions. Select it explicitly
with `--dataset-dir` for a private comparison. Existing configurations
continue to use their original prompts. The cached token rows and reviewed
Serving snapshots have separate content-addressed locations so a comparison
does not replace the inputs of the daily jobs.

## Optional device swimlanes

Explicitly invoke [`$v41-device-swimlane`](../.claude/skills/v41-device-swimlane/SKILL.md)
for a case, for example `$v41-device-swimlane throughput EP64 B64`,
`$v41-device-swimlane lowlat 128K` or `$v41-device-swimlane prefill 4096`.
The private report includes an AIC/AIV SVG per rank, raw records and a
selected Perfetto trace. Ordinary runs and daily jobs never invoke the
skill. Decode uses a separate diagnostic replay whose timings are excluded
from performance comparisons. Prefill reuses its existing device-span records.
