# Daily A5 reports for PR 2198

The single host job runs the [throughput](../v41_dspark_eval/README.md)
and [lowlat](../v41_lowlat_eval/README.md) suites sequentially at 03:00
Asia/Shanghai. Both use eight physical A5 devices via `task-submit`.
The default `latest` deployment synchronizes the three upstream main
branches at the start of the daily run. Both suites share a single
[component lock](../v41_dspark_eval/README.md#component-modes). The host
keeps the PR driver at its reviewed deployment commit. A new PR push
cannot replace that driver automatically. The version file in each report
distinguishes the decode components from the producer of the real KV.

Store `fixed` or `latest` in the host's private `version-mode` file to
select a deployment. An explicit `--version-mode` overrides it. Fixed mode
keeps the pinned component environments and skips upstream sync.
Both modes require the same [natural input release](../v41_dataset/README.md).
A failed sync stops both tracking jobs. Later failures affect only the
suite that failed and leave its previous measurement visible.

## Tracking measurements

The throughput comment requires three independent groups. The two timing
groups replay the same immutable weights, 128K snapshot, component lock,
EPLB mapping and acceptance plan. Each uses B8/16/32/64/128/256 per card,
equivalent EP64 with balanced EPLB on eight devices, three warmups and
ten measured steps, K=3 and 3.5 accepted tokens per request per step.

| Group | Configuration | Reported result |
|---|---|---|
| Accuracy | Physical EP8, all 384 target and 128 draft experts, LM-head TP8, real routing, no EPLB or forced counts | Decode from the last prompt ID, verify the generated digit and EOS against the answer key and locked Serving trace, then report all eight answers. |
| Host overlap | Ordered submission with two feedback slots and no artificial gap | Mean Host result interval from warmup return 3 through measured return 10, including all submission, synchronization and feedback costs. |
| Device performance | A separate sweep with `--device-gap auto` | Minimum of eight per-rank median Device wall times. This clock excludes time between steps. |

The [EP8 answer capture](../v41_dspark_eval/README.md#daily-ep8-generated-answers)
has zero warmup steps. The publisher checks the dedicated snapshot ID and
all eight answers independently of the two warmed timing captures.
For [ordered EP8 replay](../v41_dspark_eval/README.md#ordered-ep8-accuracy-replay)
the accuracy report includes the median and peak device gap and counts
how often the next submission starts before the previous step completes.
The first step initializes the communication domain by itself.

The [DeepInfer references](baselines/deepinfer.md) are verified independently.
The Host baseline uses DeepInfer's native zero-overhead scheduling in
the completion engine. Each batch has three continuous return windows,
including the final drain. The loader checks per-rank submission order
against the preceding result on all twelve transitions per window.
The Device baseline preserves the original unpaced measurements. Each
table uses its own clock for latency and rates. A Device advantage need
not imply higher continuous output. Each group has a report, a terminal
transcript and original Host timelines with private fields removed.
The publisher rejects missing groups, duplicate measurements and mismatched
inputs. When queued work crosses midnight, all three groups must still
share one lock, span at most twelve hours and finish on the publication
day in Beijing. The title records both dates. The earlier fixed-mode captures remain separate from this protocol.

Low latency stays independent. It measures TP8, batch one, 16K and 128K,
K=7 and five tokens per steady step over 10+100 steps. Device wall is the
minimum per-rank median. Group TPOT is the sum of step maxima divided by
500 tokens. Low latency has its own report, terminal log and full trace.
The Prefill job publishes [its separate evidence](../v41_prefill_eval/README.md).

## Natural input baseline

The raw reports and version files identify the input release.
Throughput uses all eight requests at 128K. TP8 selects rank 0, request 0
at 16K and 128K. Old prompt files, previously converted TP8 plans and
measurements without a matching dataset and snapshot identity are
ineligible for this baseline. Keep historical reports separate.
Each preflight checks the manifest and the appropriate private plan or
configuration against the [Serving lock](../v41_dspark_eval/snapshot_lock.json).

## Host swimlanes and gaps between decode steps

Each Decode comment includes a collapsible Host swimlane section between
the performance table and component versions. Expand it to see every
measured case with links to the full-size SVG and Perfetto JSON.
The title links to the full report with the same swimlanes and earlier
submission counts. Each figure shows all measured steps and four
consecutive steps in detail.
Download the adjacent JSON and open it in Perfetto to zoom into any
step. The compact trace uses relative time and logical tracks for Submit,
Dispatch, Native Prepare, Device execution and Complete. Its track IDs
are synthetic. Actual OS IDs and raw log attributes stay private.

1. The two drivers set TIMING and `SIMPLER_DEVICE_STRACE_ENABLE=1`
   before creating workers. With file logging they bind a fresh Host
   directory and preserve stderr and the flushed process logs together.
   They keep the original wall timing and acceptance checks.
2. After the allocation ends, [the publisher](publish.py) verifies the
   samples and runs the Simpler [Host Swimlane workflow](https://github.com/hw-native-sys/simpler/blob/a8e2a4e567980bdd4c871999019489a92f85188c/.claude/skills/host-swimlane/SKILL.md).
   In the selected runtime environment the equivalent command is
   `python -m simpler_setup.tools.host_trace "$LOG" --runtime host_build_graph -o HostTrace.json`.
   The full Perfetto traces and physical thread identities remain in
   `OUT/host-traces/`. Fixed mode uses the tracking exporter to read
   the archived runtime format. Missing cycle markers, ambiguous flows,
   incomplete captures or mismatched device samples block publication.
3. [Trace validation](trace_data.py) joins each worker and invocation
   to its recorded dispatch. On each rank the gap in milliseconds is
   `1000 * (next.start_cycle - current.end_cycle) / counter_frequency_hz`.
   Each transition contributes its largest gap over eight devices.
   Report the median across 9 transitions per batch or 99 per context.
   Exclude warmup and never join different batches or prompt lengths.
   Device placement on the Host axis is approximate. The gap itself
   uses one device counter and does not depend on that placement.
4. `publication/host-gaps.csv` includes the eight gaps and a signed
   Host delta in microseconds. A negative delta means the first Submit
   of the next step began before the previous last Complete ended.
   This tests advance submission across steps. Readback, validation,
   state updates and scheduling all contribute to the observed gap.
   It cannot establish whether work inside one step is asynchronous.

## Host contract

Keep the state directory private. Each suite has an isolated, clean
`driver/` checkout, an `env.sh` selecting the toolchain and a prepared
workspace. The scheduler needs
Python 3.11, NumPy, Git, the site allocator and an authenticated GitHub CLI
with write access to the report fork and the two PR comments.

Tracking uses `tracking/driver` and its expected `tracking/driver.sha`.
To roll out TP8 NZ independently, install the reviewed lowlat checkout at
`tracking/lowlat/driver` with its own `tracking/lowlat/driver.sha`. Point
the lowlat environment, preflight and worker at that checkout and the
same offline NZ pack as the warmer. The publisher verifies the selected
driver and still requires the shared component lock. Throughput continues
to use the original tracking checkout and its compiled programs.
Install [sync.sh](sync.sh) at `tracking/sync.sh`. The local `site.sh`
sets `TRACK`, `DRIVER`, `V41_DRIVER_SHA`, the throughput workspace `D`,
its CLI `E`, the build root `BASE`, `V41_EVAL_SOURCES`, CANN and a trusted
Python 3.11 `V41_SEED_VENV`. The [input selector](select_run.py) reads the checked `resolved.json`,
`tracking/inputs.json` and the local throughput configuration. It binds
the approved release and writes `resolved.sh` with the selected
`PYPTO_SRC`, `SIMPLER_ROOT`, `PTO_ISA_ROOT` and `PTOAS_ROOT` plus the
workload input paths and per-suite configuration.
The sync script checks the checkout, runs
the throughput CLI's `sync --version-mode latest` once, builds the selected
pair with `build-toolchain.sh` and publishes `tracking/latest.json`.
The scheduler saves a copy in the dated run directory. For each suite
under `tracking/`, `prepare.sh` checks the public inputs and prepares the
matching programs on CPU. Site adapters supply paths, CANN and the
preinstalled Python dependencies. `versions.json` records the lock, driver,
capture and build information for verification before publication.

Run the scheduler and publisher from the same clean checkout as the
release locks. For a private `bin/` deployment, link the entry points to
that checkout so its `scripts/v41_dataset/` and snapshot lock stay together.
Each site's `versions.json` must include the fields returned by
`reports.input_versions(suite)`, derived from the immutable release.
Check the actual inputs independently before recording them. A fixed
deployment also needs a clean `driver/` with `driver.sha`, its own component
metadata and the same natural KV inputs. Retire old site adapters that
select prompt files or unversioned snapshots.

The scripts under the state directory are trusted site adapters. On the
deployment host the following interfaces are used.

- Tracking throughput preparation builds one EP8 accuracy program and six
  EP64 performance programs. `throughput/board.sh accuracy OUT/accuracy "$TASK_DEVICE"`
  runs `accuracy --snapshot-dir "$ANSWER_SNAPSHOT" --accuracy-mode token --max-steps 40 --host-trace`
  and saves `display-accuracy.log`. For each pair of batches, run
  `throughput/board.sh host OUT/host 8,16 "$TASK_DEVICE"` with
  `--device-gap off`, then the independent `device` stage in `OUT/device`
  with `--device-gap auto`. Repeat for 32,64 and 128,256. Each side saves
  `display-8_16.log` and its counterparts, plus one trace per case.
  `throughput/report.sh DIR` creates each performance report in `DIR/report`.
  `throughput/verify-run.sh DIR` checks all 480 dispatches per group against
  saved results and emits `verified-traces.csv`. Boards must use a private
  temporary directory. An optional `warm.sh` accepts the arguments of
  `warm.py` and maintains a readiness marker for the entire selected suite.
- `lowlat/preflight.sh` checks the native extension, inputs and compiled
  program against `lowlat/versions.json`. `lowlat/board.sh perf OUT
  "$TASK_DEVICE"` runs both lengths in one allocation with a fresh output
  directory. The allocator transcript goes to `OUT.log`.
  `lowlat/verify-run.sh OUT` replays the 1,760 trace records on CPU,
  verifies all measured steps and regenerates the report for comparison.
- `inputs.json` maps `checkpoint`, `throughput` and `lowlat` to the shared
  original checkpoint, the checkpoint-specific packed weight directory and
  the real TP8 weight pack, respectively. Tracking lowlat requires an
  [offline TP8 NZ pack](../v41_lowlat_eval/README.md#2-prepare-the-tp8-weight-pack)
  for both preparation and warming. Keep the native pack for fixed mode.
  When a tracking site selects
  verified read-only replicas, put the same selected paths used by the
  workers in `tracking/inputs.json` for the warmer. Fixed mode always
  reads the original paths.
- `comments.json` maps `throughput` and `lowlat` to integer GitHub issue
  comment IDs. Only the original author's marked comments on the open PR
  are eligible. The scheduler cannot create or delete comments.

## First publication

Run both suites once. Keep each successful report alongside its original
private data. Preview and inspect the sanitized files before uploading.
Use either suite name in these commands.

```bash
python3 publish.py preview throughput "$OUT" --state "$STATE"
python3 publish.py upload throughput "$OUT" --state "$STATE"
```

Upload pushes only the curated files to `reports/pr-2198-daily` in the fork.
It writes the proposed body to `OUT/publication/comment.md`. Create the two
top-level comments once from the generated bodies, preserving their HTML
markers, and save their IDs. Links include immutable commit SHAs.
The files include the original report, timing samples, versions and the
terminal display with local paths and host details redacted. The upload adds an SVG and a sanitized Perfetto JSON per case,
plus the transition CSV. Raw Host and device traces, prompts, KV,
weights, build outputs and credentials stay private.

## Scheduled operation

```bash
python3 daily.py --state "$STATE" --check-only
python3 daily.py --state "$STATE"
```

The first command performs local preflights and read-only comment checks.
The installed cron entry invokes the second through a private wrapper.
An advisory lock prevents overlapping instances. A dated directory
`run/YYYY-MM-DD` prevents duplicate daily attempts. Inputs are warmed in
evictable host file mappings before requesting cards. The queued worker
rechecks readiness before running. Each job has a 179-second wall limit.
The default budget for warming and device work is six hours per suite
including queue time. Offline builds run before that budget starts. An unavailable device, wrong revision, invalid trace, missing batch,
failed upload or changed comment prevents that update. The other suite is
still attempted. Check `status.json` and the logs in the date directory.
The preflight and report paths do not allocate accelerators.

Use `publish.py refresh SUITE OUT --state "$STATE"` to retry a verified
same-day publication after a transient GitHub failure. A daily job never
reuses old performance results. To pause updates, remove only the managed
`pr2198-a5-daily` block from the user crontab.
