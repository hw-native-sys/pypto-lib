# DeepSeek V4.1 Flash whole-model prefill

Compare PyPTO-Lib and DeepInfer on eight Ascend 950 devices. The driver owns
its CLI, source cache, model overlays, checkpoint packing, task submissions,
results and daily comment. It reads the [shared natural prompts](../v41_dataset/README.md)
at preparation time and builds its own DeepInfer histories. Neither Decode
suite, its KV snapshots nor its daily job is required. Run the commands
below from this directory in a clean Git checkout.

## Workload

Each request ends at 131072 tokens. Requests on a rank share the prefix.
Each has 140 YoCo replay tokens. The top six physical slots are balanced
over 384 logical experts plus 32 redundant slots, with real gate weights.
Both engines use EP8, DP8, CP1 and LM Head TP1.

| New tokens/card | Requests/card × suffix | Prefix/request | DSpark/DFlash | DeepInfer nextn |
|---:|---:|---:|:---:|---:|
| 2048 | 1 × 2048 | 129024 | on | 5 |
| 4096 | 1 × 4096 | 126976 | on | 5 |
| 8192 | 2 × 4096 | 126976 | on | 5 |
| 16384 | 4 × 4096 | 126976 | off | 0 |
| 32768 | 8 × 4096 | 126976 | off | 0 |

The 2K case measures the last 2048 tokens. The source copies enable full
vocabulary embeddings and 52 physical slots per rank. For 16K and 32K,
the driver checks whether upstream already supplies capacity-specific
MHC Replay and MegaMoE kernels and a per-request Indexer bound. Only
the earlier 8K source layout needs the extra capacity patch. An unknown
layout stops preparation. Replay keeps the A5 graph heap at 16 GiB for
8K and 16K and 18 GiB for 32K, using the linear host-built graph heap.

At exactly 16K tokens per card, two known upstream source layouts hit
an AIV exception in the local slot writer during CP1 prefill. For those
layouts only, [provisioning](provision.py) selects the existing staged
writer at the capacity boundary. It verifies the joint source digest of
the forward entry, reuse bindings and writer kernel before changing the
CP1 selector in the private 16K copy. The kernel source, request count,
capacity and replay lengths stay unchanged. The version record identifies
this adaptation with `writer_16k_driver`. Other batches and unrecognized
source combinations use the upstream selector.

## Prerequisites

Use Linux, Python 3.11, Git, CMake, Ninja, CANN 9.3, the matching standalone
PTOAS distribution, PyTorch with E8M0 support, and `task-submit`. Use
absolute paths visible to local queue workers. Keep all run directories
private. Provide the original DeepSeek-V4.1-Flash-1017 checkpoint in
`PREFILL_CHECKPOINT`. Budget 325 GiB for the temporary dense, routed and
shared banks under `PREFILL_STAGE_ROOT`, another 80 GiB of shared memory
for one replay, and disk space for builds, input snapshots and raw traces.

Set `PREFILL_DI_SOURCE` to a dedicated DeepInfer checkout at
`68f0edbe7f273b2465303b014a5b763b0d3643df` with matching vendor gitlinks.
Apply the reference patches once before building.

```bash
python3 eval.py patch-deepinfer
```

Build DeepInfer and its Ascend extensions in place using its Ascend
installation procedure with `DEEPINFER_ACCELERATOR=ascend`. Set
`PREFILL_DI_PYTHON` to that environment's Python. Set `PREFILL_DI_ENV` to
a shell file that configures CANN, the local extensions and their library
and JIT cache paths inside each capture allocation. Keep PyPTO out of that
environment. Set `PREFILL_CANN_ENV` to the shell file that loads CANN and
the checkpoint path for PyPTO workers. Source it in the launcher too.
The replay wrapper then loads the run's own toolchain selection.
`PREFILL_SOCKET_ROOT` can specify a short writable directory for IPC.

## Independent run

Set `CACHE` to a private source cache and `WORK` to a new work directory.
Use a fresh staging directory per run and remove its banks after replay.
The one-command sweep never writes to GitHub.

```bash
python3 eval.py run --workdir "$WORK" --sources "$CACHE"
```

The same run can be split into phases. Preparation synchronizes and builds
on CPU. Only capture and replay request devices. To restrict compile,
capture or replay, append e.g. `--tokens 4096 2048`. Capture 4K first to
export the 40 layers and Engram projections used by all five cases.

```bash
python3 eval.py prepare --workdir "$WORK" --sources "$CACHE"
python3 eval.py compile --workdir "$WORK"
python3 eval.py stage --workdir "$WORK"
python3 eval.py capture --workdir "$WORK"
python3 eval.py replay --workdir "$WORK"
python3 eval.py accuracy --workdir "$WORK"
python3 eval.py report --workdir "$WORK"
```

[Source selection](sync.py) takes the independent main heads of
PyPTO-Lib, PyPTO and Simpler once per sweep by default. For a reproducible
release run, pass `--version-mode fixed` with either `--pins-file` or the
full `--pypto-lib-commit`, `--pypto-commit`, `--simpler-commit`,
`--pto-isa-commit` and `--ptoas-version` values. Fixed mode never queries
the upstream main branches and checks that PTOAS and PTO ISA agree with the
selected PyPTO and Simpler sources. The optional `PREFILL_SEED_VENV` supplies
trusted Python dependencies. The driver, selected heads, original runtime gitlink
and toolchain versions are saved in `versions.json`. A failed sync, build
or model patch stops the run. On the affected PyPTO source fingerprint,
the [InitMemRef patch](patches/init_memref.patch) remaps dynamic return
dimensions to the rebuilt parameters. The signature verifier stays active.
The report identifies patched builds. No PR push changes the deployed driver.

## Natural prompt baseline

Manual and scheduled runs use the same eight 128K book excerpts and
reading questions. The default directory is the content-addressed release
under `/data/disk2/models/pypto-lib/v41_dspark_eval/datasets`. To use a local
mirror, pass an absolute directory containing the same verified release to
`prepare` or `run`. Missing or changed inputs stop the run. A previous
work directory without the frozen release cannot be reused.

```bash
python3 eval.py prepare --workdir "$WORK" --sources "$CACHE" --dataset-dir "$DATASET_DIR"
```

Preparation calls `scripts.v41_dataset.dataset.load` for 131072 tokens.
It freezes all eight prompts, question texts, answers and token
hashes under `real-di/`. The run pins the dataset ID and manifest SHA-256 in
`versions.json`. Later stages take only the work directory and can proceed
without the source dataset or either decode job.

Each timed DP rank uses the question with its own zero-based rank number,
in all five cases. Every request on that rank forks its own rank's prefix
and repeats the final 2048 or 4096 tokens from that same prompt. The
capture and replay check every replica's token IDs and positions. The
standalone accuracy pair uses question 0 on all ranks, with the first
character of its recorded answer as the expected result. Its Engram plan
and SWA checks use the frozen question 0 sequence. The separate balanced
4K diagnostic compares each rank against its own answer.

`alignment-summary.json` and `accuracy.json` record the dataset ID, question
indices, expected first characters and full input hashes. The local
`result.md` retains the dataset ID and request assignment. Keep measurements
from before the input change separate. Publication validates all eight frozen prompts
and rejects incomplete evidence or a result marked as a local comparison.

### Shared checkpoint rows for dataset accuracy

For the pinned release, the natural 4K capture first looks for a read-only
Engram bank in
`/data/disk2/models/pypto-lib/v41_dspark_eval/dataset_engram/<dataset_id>/<checkpoint_identity>/`.
Set `PREFILL_DATASET_ENGRAM_ROOT` to another absolute cache root to use a
mirror. The first prompt SHA-256 and the checkpoint metadata identity must
match the [release pins](real-di/shared_engram.py). The identity includes
the resolved checkpoint directory, config, tokenizer, shard index and
each shard's name, byte count and modification time in nanoseconds.

A hit copies `map.pt`, `layer-1.pt` and `layer-14.pt` into a private
staging directory and checks all three lengths and SHA-256 digests before
deserialization. This replaces a scan of the two large Engram shards with
about 1.24 GB of reads. Missing releases fall back to normal preparation.
An incomplete, writable, symlinked or mismatched release stops preparation.
The suite never writes to this cache. Only the accuracy capture uses this
lookup. The timed cases keep the fixed Engram values.

## Fixed-input accuracy

Accuracy runs a separate 4K graph with natural expert selection on the same
52-slot bank. The first 384 slots hold the original logical experts. The last
32 slots replicate the first 32. DeepInfer builds a new prefix and exports a
fresh input snapshot with the balanced ID override disabled. PyPTO uses the
gate-selected logical IDs directly. History, overwritten rows and binaries
are private to that pair. The five timed cases retain forced physical routing.

The accuracy graph uses request 0 on all eight ranks. It asks how many
people took the Peach Garden oath in *Romance of the Three Kingdoms*.
The expected first character is `3`. [accuracy.py](accuracy.py) verifies
the full prompt hash and checks the terminal 4096 input IDs and positions
again when reporting.

The accuracy check also requires `natural/continuation.json`. The continuation
producer must consume the KV state written by the same PyPTO Prefill replay and
the matching reference KV state. Its `v41_prefill_continuation_v1` record has
one row per rank, a `prefill_input_digest`, `kv_provenance` for both producers,
and `pypto` and `reference` sides containing `token_ids`, `eos`, `eos_index`,
`state_checks`, and UTF-8 `text`. The checker compares 64 token positions,
including EOS when it occurs before position 64. It rejects missing provenance,
failed state checks, invalid text, token mismatches, and a missing continuation
record. Run `python3 eval.py accuracy --workdir "$WORK" --continuation PATH`
to select an explicit record. A live Decode adapter can be wired with `--continuation-command 'decoder ...'`. The command receives `PREFILL_HANDOFF`, `PREFILL_CONTINUATION_OUT`, and `PREFILL_WORKDIR` and must consume the handoff written by the Prefill replay. Without this file, accuracy fails closed.

The accuracy run uses the full checkpoint vocabulary for both the 126976
prefix tokens and the 4096-token tail. [CPU preparation](real-di/real_engram.py)
enumerates the actual n-grams, keeps each address on its original four-way
owner and packs only the rows that occur in this prompt. DeepInfer checks
every prompt chunk against the full hash sequence. PyPTO validates the
captured hashes and reads back every uploaded FP8 value and E8M0 scale.
The reduced allocation provides storage only. Its vocabulary and constant
performance fixture do not determine the accuracy lookup values.

Without the shared lookup, preparation reads the two Engram shards.
A site with
an immutable local replica can set both `PREFILL_ENGRAM_CACHE` (directory)
and `PREFILL_ENGRAM_RECEIPT` (trusted JSON file). The receipt maps each
checkpoint shard filename to `original` and `cache` resolved paths,
`original_id` and `cache_id` arrays of device, inode, size, mtime and ctime
in nanoseconds, `chunk` of 4194304, and the ordered `sha256` block digests
obtained from that checkpoint. Each use checks the file identities and
every block before extracting rows. The lookup bank occupies about 1.24 GB
of private disk space.

DeepInfer copies the unmasked target logits once during input capture.
PyPTO reads the active terminal logits after replay. Both use greedy argmax
outside the timed window. Decode each first token with the checkpoint
tokenizer and compare its first Unicode character to the expected answer.
Report the two
rank-zero characters and token IDs, each engine's eight-rank hit count,
character agreement and token-ID agreement. A special token or incomplete
UTF-8 character cannot pass. This is a single-prompt check under natural
routing and checkpoint Engram lookup. It does not measure general model quality.

After preparation and weight staging, run
`python3 eval.py accuracy --workdir "$WORK"` to compile, capture and replay
the accuracy pair alone. Inspect the eight rows in `accuracy.json`. The
full sweep includes this check automatically. The balanced comparison is
logged separately when available. The local report records a mismatch
as a failed accuracy check. Missing or mismatched input evidence blocks
publication.

## Measurements and checks

DeepInfer builds the real prefix and exports input IDs, X, positions,
historical K, Index K and scales, SWA rows, sampling controls and Engram
hashes outside the timing window. The prefix builder counts both committed
and in-flight tokens and drains scheduled writes at the checkpoint before
forking. Advancing by another step would overwrite the sliding window with
tail rows. For both 4K runs, CPU staging projects the last 127 prefix
keys directly from the checkpoint embeddings. Every first-layer SWA row
must exceed 0.98 cosine similarity on its 448 non-rotary channels, allowing
for FP8 quantization. This checks contents even if ring indices still match.

All five performance cases use the real 40-layer checkpoint
with a fixed Engram lookup table at one quarter vocabulary and four-way
sharding. Two warmup steps audit every layer's receive counts.
PyPTO restores overwritten cache rows before every invocation. It checks input alignment, finite outputs and draft cache writes.
These checks do not establish agreement of final model outputs.

For each of five measured steps, take the maximum of eight device spans.
Report the median of those maxima. PyPTO discards one initial iteration
and measures the per-invocation AICore wall from Simpler timing records.
The report lists Device wall separately. The latter covers full device
execution and can include work outside the AI Core interval.
DeepInfer measures the first through last device kernels, including sampling
and final mapping and EPLB. The comment reports trace-derived tokens/s/card
and `100 × (PyPTO ms / DeepInfer ms − 1)`. Negative values mean lower PyPTO
latency. The separate DeepInfer steady host samples in the shape files
use a different interval.

Manual runs retain `result.md`, `real-comparison.csv`, `real-samples.csv`,
`alignment-summary.json`, `host-traces/` and `deepinfer-megamoe.csv`.
Each allocation can wait for up to four hours in the queue. The board
runtime limit remains 179 seconds. After failure, confirm the queue job
has stopped before retrying. Archive
the failed case including its task ID, status, log, DFX session and initial
cache writes. Use a fresh work directory when changing inputs or sources.

### HostTrace downloads

Normal performance and accuracy replays enable the Simpler Host timing
and device counters. The default leaves chip swimlanes disabled. The
performance capture contains one warmup and five measured executions on
each rank. Accuracy uses one independent execution. After releasing the
devices, `report` exports each recording with Simpler's `host_trace` CLI
and matches every device interval against its original process and invocation.
Missing events, incomplete logs and mismatched timings stop publication.
For a separate diagnostic replay only, set `PREFILL_CHIP_SWIMLANE=1` in
a new workspace. That replay cannot supply the performance report.

Run `python3 publish.py "$WORK" --bundle` to preview the public files in
`$WORK/publication/` without contacting GitHub. The original HostTrace
files in `host-traces/` are private. The public Perfetto JSON files keep
all captured tracks, events, relative times and flow edges, including
warmup. They replace machine identities with logical numbers and omit
absolute clock values and local paths. Only known progress and verification
lines from the replay transcripts are shared. The ZIP archive contains
all five performance recordings and the natural-routing accuracy trace.
The publisher writes immutable revision links to the report, terminal
log, ZIP and six individual Perfetto views after a verified push to
`reports/pr-2198-prefill` in the fork. To upload the attachments and
write the linked comment to `publication/comment.md` without changing
the installed comment, use `--upload --state "$STATE"`. For an overnight
manual upload, all seven original task receipts must match one run of at
most twelve hours. The last task and the timing reports must finish on
the day of publication. The title shows both dates.

The selected model determines whether Engram stores separate payload and
scale windows or one packed 264-byte row. Both layouts retain the same
256 payload bytes followed logically by eight scale bytes. The accuracy
check reads back all used rows from both replicas. For forced routing,
the driver preserves the model's fused or standalone gate and replaces
only the physical dispatch IDs.

## Daily operation

Pin the deployed checkout in `$STATE/driver.sha` using `git rev-parse HEAD`.
Use a dedicated state directory, scratch directory and schedule. The local
scheduler starts at 00:10 Asia/Shanghai. Set `SCRATCH` to the parent of the
private `sources/` cache and `STAGE` to the parent of temporary bank directories.
The following commands use the same environment as a manual run.

```bash
python3 daily.py --state "$STATE" --cache "$SCRATCH" --stage "$STAGE" --check-only
python3 daily.py --state "$STATE" --cache "$SCRATCH" --stage "$STAGE" --refresh
```

The first command tests synchronization, building and provisioning without
requesting cards. The second requires an authenticated GitHub CLI and
the prefill comment ID. Omit both switches for a private daily run.
One lock and one dated directory prevent overlapping or duplicate attempts.
The job keeps logs, the version lock, frozen prompts, verified samples and
the summary in `$STATE/run/YYYY-MM-DD`. Temporary weights, per-process logs and KV are released
after processing. A failure preserves the last published comparison.

Preview a complete same-day run with `python3 publish.py "$WORK"`.
The PR comment contains the dated title, performance and accuracy data,
component versions and links to the report, terminal output and full Host traces.
See `result.md` for the first-character results, measurement details
and build notes.
Use `python3 publish.py "$WORK" --state "$STATE" --create` once to install
the marked comment or recover its ID. For a same-day retry use `--refresh`.
Publication recomputes the comparison from 400 samples, checks the open PR,
owner, marker and comment ID, and verifies the edited body by reading it
back. Scheduled refreshes cannot create or delete comments.

Run `python3 -B -m unittest discover -v` from this directory. Use the
PyPTO Python environment to include the CPU PyTorch lookup tests.
