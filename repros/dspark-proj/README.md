# dspark-proj performance reproduction

This draft compares the V4.1 Flash production PyPTO projection from PR
#2120 with a standalone C++ reproduction of DeepInfer's quantization
and GEMM schedule. Both paths use the same seed-21 BF16 activations,
seed-17 K-contiguous FP8 weights, and upward MXFP8 activation rounding.
The four M values are 32, 64, 128, and 256, with K=15360 and N=5120.

The C++ cast uses native Ascend SIMD and DMA, fixed 64-block dispatch,
and pair-major E8M0 scales. The GEMM calls the DeepGEMM-Ascend kernel
with the corresponding DeepInfer tiling. The benchmark prepares a local
header overlay for the PyPTO kernel entry ABI and C++17 parsing. It
reads the vendor checkout as a dependency. The C++ path uses external
activation payload and scale buffers and checks both byte-for-byte.
Both paths check their BF16 output against the same Torch reference.

## Run on Ascend 950 A5

The comparison used pypto `015edf82b1a57d8bcc4b417674fd12a15d37b8f1`,
simpler `df2d339d063f89b06bc2ef2fd4927e545f6b19e9`,
PTO-ISA `01439aa71c1affc1751d60efa55324978bcfc533`,
PTOAS 0.79 and CANN 9.3.0. The simpler checkout differs from the PyPTO
gitlink `459ce7c2f1951d654367ebdd613dd4a19c8b6dce`.

From the root of this draft checkout, prepare the artifacts and
synthetic data on the host. Use the public
[DeepGEMM-Ascend revision](https://github.com/deepseek-ai/DeepGEMM-Ascend/tree/fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7).

```bash
git clone https://github.com/deepseek-ai/DeepGEMM-Ascend.git /tmp/dspark-deepgemm
git -C /tmp/dspark-deepgemm checkout fd5d22d85e17d6b47bab5587a53cde4a7c3c7cf7
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python repros/dspark-proj/benchmark_draft.py build_output/dspark-proj-repro \
    --deepgemm /tmp/dspark-deepgemm
```

Run the prepared cases on one card. Compare the AICore wall P50 over
100 measured iterations after five warmups for each path.

```bash
task-submit --device auto --device-num 1 --timeout 900 --max-time 420 \
  'export PYPTO_BENCH=1 PYPTO_BENCH_WARMUP=5 PYPTO_BENCH_ROUNDS=100 SIMPLER_DEVICE_STRACE_ENABLE=1;
   python repros/dspark-proj/benchmark_draft.py build_output/dspark-proj-repro --device "$TASK_DEVICE"'
```

## Compact N80 compiler probes

Each command compiles a single extraction from the second half of
an N160 L1 panel and shows the diagnostic in the measured toolchain.

```bash
python repros/dspark-proj/compact_n80_draft.py extract
python repros/dspark-proj/compact_n80_draft.py extract_into
```

The first uses a physically N96 destination at column offset 80.
The second preallocates a physical N96 destination with valid width 80.
These two cases distinguish the source bounds check from the requirement
for a fully valid destination.
