# DeepSeek V4.1 Flash evaluation

Choose the suite by the model entry being measured. Each one owns its command line, work directory, model layout, runtime session, tests and reports.

| | [Throughput](v41_dspark_eval/README.md) | [Single-request latency](v41_lowlat_eval/README.md) |
|---|---|---|
| Model under `models/` | `deepseek_v4_1_flash` | `deepseek_v4_1_flash_lowlat` |
| Command | `python scripts/v41_dspark_eval/eval.py` | `python scripts/v41_lowlat_eval/eval.py` |
| Workload | Requests per card, native or equivalent EP | One request shared by eight TP ranks |
| Draft width | 3 | 7 |
| Performance | Separate unpaced Host and paced Device sweeps, plus full-expert EP8 token checks | Five tokens per steady step at 16K and 128K, step latency and time per output token |
| Weight format | Shared backbone and EP expert banks | Native rank-major TP8 checkpoint pack |

[Whole-model prefill](v41_prefill_eval/README.md) runs a separate eight-card
EP8 sweep at 128K. It captures real DeepInfer inputs and replays 2K, 4K,
8K, 16K and 32K new tokens per card. Run
`python scripts/v41_prefill_eval/eval.py --help` for its standalone CLI.
The prefill scheduler resolves its own versions and updates a separate PR comment.

Lowlat has its own [Simpler pin](v41_lowlat_eval/README.md#lowlat-simpler-pin).
Keep the two toolchain environments separate when their revisions differ.

The serving capture is a read-only input to the latency suite. The latency converter restores one request at a time and builds its own KV, sampling and draft state. Keep the prepared programs, weights and result files in separate directories. A throughput report cannot be replayed as a latency measurement.

## Shared natural inputs

The [natural prompt bank](v41_dataset/README.md) is the default for all
three benchmarks and the daily jobs. Throughput and Prefill use the same
eight 128K requests. TP8 takes the first request at 16K and 128K. Each
benchmark remains independently runnable. Keep the same dataset ID when
comparing measurements. Regenerate old configs and plans in a fresh
workspace before running the new baseline.

## Optional device swimlanes

Explicitly invoke [`$v41-device-swimlane`](../.claude/skills/v41-device-swimlane/SKILL.md)
for a case, for example `$v41-device-swimlane throughput EP64 B64`,
`$v41-device-swimlane lowlat 128K` or `$v41-device-swimlane prefill 4096`.
The private report includes an AIC/AIV SVG per rank, raw records and a
selected Perfetto trace. Ordinary runs and daily jobs never invoke the
skill. Decode uses a separate diagnostic replay whose timings are excluded
from performance comparisons. Prefill also needs a separate diagnostic replay with
`PREFILL_CHIP_SWIMLANE=1`. Daily measurements use Host traces by default.
