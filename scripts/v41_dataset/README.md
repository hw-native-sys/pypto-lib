# Shared natural prompts for V4.1 Flash

The default benchmark dataset has eight requests at exactly 16,384 and 131,072 tokens.
Each request contains a continuous excerpt from one book, its title and a
reading question with a one-digit answer. Each shorter excerpt is the
beginning of the longer excerpt for that rank. Both end with the same
question. The lengths include the chat template and generation marker.
All three benchmarks select this release automatically. The upstream
component policy controls the model and toolchain independently. Switching
between fixed and tracking components never selects older prompts.

[Sources and questions](sources.json) pins each UTF-8 file by Git revision
and SHA-256, with author, language, extraction markers and answer. The
[release lock](release.json) records the Flash-1017 tokenizer digest and
per-request text and token hashes, as well as the digest of the concatenated
little-endian int32 rows used by Serving. Only public-domain works as
identified by their US catalog entries were selected. Check the applicable
terms for your location before redistribution. See the
[Project Gutenberg license](https://www.gutenberg.org/policy/license.html).

| Rank | Language | Source | Question topic | Reference digit |
|---:|---|---|---|---:|
| 0 | Chinese | [Romance of the Three Kingdoms](https://www.gutenberg.org/ebooks/23950) | Peach Garden oath | 3 |
| 1 | Chinese | [Dream of the Red Chamber](https://www.gutenberg.org/ebooks/24264) | Unused stones | 1 |
| 2 | Chinese | [Journey to the West](https://www.gutenberg.org/ebooks/23962) | Continents | 4 |
| 3 | Chinese | [Water Margin](https://www.gutenberg.org/ebooks/23863) | Lines of verse | 8 |
| 4 | English | [Moby-Dick](https://www.gutenberg.org/ebooks/2701) | Tallow candles | 2 |
| 5 | English | [War and Peace](https://www.gutenberg.org/ebooks/2600) | Invitation time | 7 |
| 6 | English | [The Voyage of the Beagle](https://www.gutenberg.org/ebooks/944) | Dust samples | 5 |
| 7 | English | [Personal Memoirs of U. S. Grant](https://www.gutenberg.org/ebooks/4367) | Age of Noah Grant | 9 |

## Read the local release

Run from the repository root. The site release is read-only for consumers.
Verification and loading use the Python standard library. Changing the
question, rank order, source, tokenizer or any prompt invalidates the lock.

```bash
DATASET=$(python3 -c 'from scripts.v41_dataset.dataset import default_directory; print(default_directory())')
python3 -m scripts.v41_dataset.dataset verify "$DATASET"
```

The default root is `/data/disk2/models/pypto-lib/v41_dspark_eval/datasets`.
The final directory name is the SHA-256 of the canonical release metadata.
Each directory contains `manifest.json`, `16384.i32`, `131072.i32` and
human-readable UTF-8 requests under `16384/` and `131072/`. The integer
files contain eight dense rows in rank order. There is no pickle payload.

```python
from scripts.v41_dataset.dataset import default_directory, load

bank = load(default_directory(), 131072)
assert len(bank["prompts"]) == 8
print(bank["dataset_id"], bank["hashes"][0], bank["questions"][0])
```

## Rebuild and verify

Building requires `tokenizers==0.21.4` and the Flash-1017 checkpoint
tokenizer. The following command downloads only the pinned public text
sources. For offline builds add `--sources DIR` with original files named
`pg<ID>.txt` including their exact line endings. The build verifies original
bytes before decoding. Supply a writable private root, or use `--shared`
as a cache maintainer to allow read-only access by other users.

```bash
DATASET=$(python3 -m scripts.v41_dataset.dataset build \
  --root "$WORK/datasets" --tokenizer "$CHECKPOINT/tokenizer.json")
V41_TEST_DATASET="$DATASET" python3 -m unittest scripts.v41_dataset.test_dataset
```

The builder removes the source file wrapper using the pinned anchors,
reflows hard line breaks, selects a sentence end and restores only enough
original line wraps to fit the exact token budget. It verifies a full
tokenizer round trip. No padding IDs, random tokens or cycled passages are
added. An existing release is verified in place. A broken release stops the
build. Publish only fully verified, immutable revisions.

## Consumer defaults

No prompt argument is needed on the A5 host. An optional
`--dataset-dir "$DATASET"` points to an absolute, byte-identical copy
of this release. Keep converted state, results and logs private. When
migrating, start with a fresh work directory, regenerate any old throughput
config with `init-config`, and run TP8 and Prefill `prepare` again.
Remove old prompt file and snapshot arguments from benchmark launchers.
Do not reuse an output directory containing retired inputs.

* [Throughput](../v41_dspark_eval/README.md) uses the 128K bank on
  `perf`. Each rank expands its own request into independent KV pages.
  [Native EP8 accuracy](../v41_dspark_eval/README.md#daily-ep8-generated-answers)
  uses the same 128K prompts with a separately locked pre-answer capture.
  Each rank must generate its own answer and EOS.
* [Low latency](../v41_lowlat_eval/README.md) uses rank 0, request 0 at
  16K and 128K. Use the same release for `prepare` and `perf`.
* [Prefill](../v41_prefill_eval/README.md) consumes the 128K prompts on
  `prepare` or `run`. Its five timed cases use one source per rank and
  the same suffix lengths as the existing matrix. The separate natural
  routing check repeats request 0 on all eight ranks. This checks one
  first character and does not establish accuracy for all eight questions.

Only the prompt bank is common to all three. Prefill builds its own
histories with DeepInfer. The two Decode suites consume verified Serving
snapshots under `dataset_snapshots/<dataset_id>/<checkpoint_id>/` beside
`datasets/`. A new release needs its own captures and a reviewed
[snapshot lock](../v41_dspark_eval/snapshot_lock.json). Invalid or missing
artifacts must fail validation. The legacy snapshot is never substituted.

The optional [Prefill Engram cache](../v41_prefill_eval/README.md) lives in
`dataset_engram/<dataset_id>/<checkpoint_id>/` under the same site root.
It covers request 0 for the independent first-character check. Prefill
copies and verifies the three files before use. With no cache, it builds
the lookup privately from the checkpoint.

## Site cache inventory

On the A5 host the shared root is
`/data/disk2/models/pypto-lib/v41_dspark_eval`. For the published release
the following paths contain about 2.39 GiB in total. The dataset ID comes
from the release lock. The checkpoint ID identifies Flash-1017.

| Content | Path below the shared root | Files | Consumers |
|---|---|---:|---|
| Prompts and token IDs | `datasets/<dataset_id>/` | 19 | All three |
| Serving state, pools and reference traces | `dataset_snapshots/<dataset_id>/<checkpoint_id>/` | 104 | Both Decode suites |
| First-question Engram rows | `dataset_engram/<dataset_id>/<checkpoint_id>/` | 3 | Prefill accuracy |

Consumers have read access. Keep per-run weights, intermediate state,
reports and traces in a separate writable workspace. The prompts can be
verified without a model installation. Use the Decode environment for an
optional CPU check of both published Serving captures from the repo root.

```bash
python3 - <<'PYVERIFY'
from scripts.v41_dataset.dataset import default_directory
from scripts.v41_dspark_eval.dataset_kv import LENGTHS, verified_snapshot

checkpoint = "d7695d5e35774fff0a50a9d1d99f12781654fd11e5011a19a7c859955d57b114"
for n in LENGTHS:
    path, record = verified_snapshot(default_directory(), checkpoint, n)
    print(n, record["snapshot_id"], path)
PYVERIFY
```

## Audit the baseline change offline

The A/B reader accepts archived measurements from the retired inputs as A.
It cannot generate them or start a benchmark. Use matching pinned sources,
weight layouts and timing matrices for A and B.
Keep the individual traces and the outputs of the Prefill alignment and
accuracy checks. From the repository root run

```bash
python3 -m scripts.v41_dataset.compare \
  --throughput "$OLD_EP64" "$NEW_EP64" \
  --lowlat "$OLD_TP8" "$NEW_TP8" \
  --prefill "$OLD_PREFILL" "$NEW_PREFILL" \
  --out "$PRIVATE_REPORT"
```

Each pair takes the archived results directory followed by the natural
input results directory. EP64 has six `ep64/gb*.json` files, TP8 has `results.json` and
Prefill has `real-comparison.csv`, `real-samples.csv`, `versions.json` and
`accuracy.json`. The tool writes `summary.json` and `summary.md`. Omit a
suite while it is still running. A supplied pair with missing, invalid or
incompatible data yields a nonzero exit code. The default
`--threshold-pct 5` flags changes for retesting. Examine absolute times,
the two accuracy checks and run-to-run variation when interpreting a change. The comparison never updates daily results.
