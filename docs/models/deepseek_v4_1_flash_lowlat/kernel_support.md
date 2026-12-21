# V4.1 lowlat decode kernel coverage

The model compiles from PyPTO and the C++ files registered with `@pl.jit.extern`. Build artifacts, generated orchestration and kernel metadata need no edits. The observations below apply to PyPTO `2f2e3290d`, Simpler `0a640a44c`, PTOAS 0.80 and PTO-ISA `b226bae3` on A5.

## Source implementations

| Stage | Implementation | Scope |
| --- | --- | --- |
| Q-A and KV, Q-B and window publication | PyPTO in `qkv_proj_rope.py` | The TP8 NZ target uses the fused reuse kernel described below. On other reuse paths the first mixed launch handles Q-A and KV. After normalization a second mixed launch computes Q-B and publishes KV on separate vector lanes. |
| Router | PyPTO in `gate.py` | The 384-expert target selects Top6 per row and compacts the routes in order. The TP8 NZ target fuses these steps into the mixed kernel. The draft keeps its own Top3 selection. |
| Shared and routed experts | PyPTO in `moe_tp.py` and `routed_expert.py` by default | The TP8 NZ layout uses a mixed C++ kernel for routed W13, activation quantization, W2 and accumulation. The six- or eight-row target with 384 experts also includes the router and shared W13 in this launch. |
| Mesh and HC | PyPTO in `comm_mesh.py` | Each row pair waits for its own peer writes. The TP8 NZ target runs the attention reduction and HC update in `mega_mesh_moe_tp8`. For 30 reuse layers (15 C2A and 15 C1A), `mega_mesh_reuse_attn_tp8` combines the MoE reduction, HC update and attention through O-B. Four C1A reindex layers use the fused index prolog. |
| DSpark draft layers | C++ externs in `dspark_attn.py` and `routed_expert.py` for TP8 NZ with five or seven tokens and 128 draft experts | `mega_dspark_attn_tp8` starts from the embedding on layer 0 and reduces the previous MoE partial on layers 1 and 2. It runs sliding-window attention through O-B. `mega_dspark_moe_tp8` reduces the attention partial and runs Top3 routing and both expert branches. A final mesh reduction updates the residual for the draft head. |
| LM head, Markov and rejection sampling | PyPTO in `lm_head.py`, `markov.py` and `sample.py` | TP8 verifies dense and point-mass proposals on sharded logits. Filtered requests gather the logits and use the shared mixed Markov score kernel before sampling. Categorical sampling retains the order of block sums. |
| Q-B and full attention TopK | PyPTO in `qkv_proj_rope.py` and `index_topk.py` with a C++ publication check in `publish_attention_topk.cpp` | With `--fuse-qb-topk` on C2A and C1A refresh, the Cube produces the query tiles. AIV0 drains the FIFO and applies RoPE. AIV1 scans the index scores in shuffled page order and maps 512 selected positions to physical cache rows. Both lanes use the same vector entry and branch on `pl.tile.get_subblock_idx()`. |
| Sparse gather, index scoring and candidate selection | C++ externs in `sparse_attention.py`, `decode_indexer.py` and `lightning_indexer.py` | By default Q-B follows index scoring and runs separately from the native attention selector. C1A candidate pool selection and reindex stay native in both modes. |

## Language and compiler limits

| Area | Evidence or reproduction | Current implementation |
| --- | --- | --- |
| FP8 register stores to padded NZ tiles, PyPTO API limit | With a 16-row NZ tile and `block_stride=17`, `reg.store` rejects an FP8E4M3FN source at register type validation. The subsequent RowPlusOne check in `src/ir/op/reg_ops/reg_ops.cpp` also requires BF16. An FP32 source reaches this second check, while BF16 passes both. | `mega_moe_nz` binds `kernels/routed_nz.cpp` and its vector functions in `routed_nz_vf.hpp`. The producer and consumer share L1 FIFOs, so the extern boundary covers the mixed launch. Native panels still use `mega_moe`. |
| Dynamic while loop with a Cube-to-vector FIFO, code generation failure | A data-dependent vector loop in the mixed Q-B launch produces an uninitialized C++ `auto` declaration for a pipe. The A5 C++ compiler rejects it. | `_publish_lane` scans the bounded token range with `pl.range` and flushes buffered slots in PyPTO. |
| Masked register store in a pipelined loop, PTOAS limitation | Adding `live` as the fourth argument to `pl.reg.store(block_masses, first, sums)` in `_categorical_sample` fails during native object assembly. PTOAS cannot prove alignment for `pto.vmi.masked_store` even though the offset advances in units of 64 FP32 elements. | Allocate 512 FP32 entries, write complete 64-lane groups and read only the 505 valid masses. The gather stays masked. |
| TopK squeeze count read in the same vector function (VF), PyPTO code generation | After `pl.reg.squeeze_store_status`, a straight-line `pl.tile.read` in the same `pl.reg_scope()` produces invalid VPTO. The AR store uses a UB pointer and `pto.tgetval` expects a Tile for that same operand. PTOAS rejects the type conflict. | Read the status Tile outside the VF. The count is in bytes, so divide by two for UINT16 indices. This workaround passed a separate A5 test. |
| TopK conditional selection in one VF, PyPTO control flow | `EmitVFHelperCall` in `src/codegen/pto/vf_codegen.cpp` rejects runtime branches inside `pl.reg_scope()`, even with a scalar condition supplied from outside. | A device scalar branch between two register scopes can gate the second VF. Dynamic integer trip counts work with `pl.hardware_loop`. |
| Dynamic row strides across mixed calls | Passing the original C2A and C1A score matrices to one mixed kernel triggers a physical stride conflict in `OptimizeOrchTensors`. The same calls to an AIV kernel alone compile. | `query_topk` views scores as 128-column panels and flattens the page table. Both views share the original storage. |
| Gate reference, Torch code generation | The Torch backend lacks `tile.mrgsort_format2`, so the CPU validation suite skips this emulation test. | Run the compiled `gate.py` case on A5 and compare target Top6 and draft Top3 with Torch. |
| CCU AllGather, experimental host graph | The generated CCU task requests an asynchronous context but its launch descriptor omits `may_defer`. | Use PyPTO mesh puts and completion counters. No change to the runtime descriptors is required. |
| Explicit incore rank-three store and indexed argument to an SPMD wrapper, experimental lowering | Storing a reshaped `[2, 1, 16]` tile can omit one partition size. Passing `x[i]` directly to an explicit incore call in an SPMD context can fail argument mapping. | The mesh uses inline PyPTO helpers. For explicit incore probes use a two-dimensional view and bind the input slice before opening the SPMD region. |

## TP8 sampling checks

For stochastic TP8 decode, the smoke entry compares each target token and acceptance flag with the seeded Torch sampler. Use `--sampling-case point-mass` to read compact proposals after a switch from greedy sampling. Use `--sampling-case filtered` to check top-k selection and dense state publication with two nearly tied Markov scores on opposite sides of a vocabulary shard boundary. Both cases accept `--spec-tokens 5` and `--spec-tokens 7`.

## Optional Q-B and attention TopK fusion

Pass `--fuse-qb-topk` when compiling `decode_fwd_lowlat.py` to use the mixed kernel on layers 2, 8, 14 and 20. By default Q-B waits for index scoring and runs separately from TopK. Both configurations leave the candidate pool and reindex kernels unchanged.

The score scan uses 2,048-element pages and processes eight pages at a time. The 512 retained candidates precede the new pages, so the histogram cutoff and stable compaction preserve scan order for equal scores. A batch uses 16-bit offsets. Global positions and physical rows use 32 bits. The scan checks both signs of BF16 NaNs within each visible row, including rows of at most 512 scores. The publisher traps on a rejected row before copying its indices to the attention output. Padding outside the visible length is ignored.

### Why the current selector does more work

For rows longer than 32,832 scores, the native `Topk512Config` in `kernels/lightning_indexer.cpp` starts with two pages. It appends only positions strictly above the current threshold. It rebuilds the selection when the aligned candidate count, including the retained 512 entries, exceeds 2,048 or the scan reaches its final block. The high-byte histogram persists across rebuilds. Only newly appended candidates update it, with counts capped at 513.

The PyPTO `_scan` calls `_compact` for every batch of up to 16,384 new scores plus the 512 retained entries. It recomputes both histograms and restores positions on each pass. Threshold filtering, incremental histograms and delayed position restoration are model implementation work. A small A5 test validated the dynamic append offset, squeeze byte count and conditional second VF for 0, 16, 17, 129 and 256 matches with a trigger of 16. The complete incremental selector and its performance remain untested.

### Synchronization and validation

The two AIV paths share a function. Static event flags in TopK disable PTOAS automatic synchronization throughout that function. The RoPE path explicitly orders conversion, table loads and stores in this configuration. The Q-B and window publication kernel retains automatic synchronization.

To check the two outputs on one A5 device, run the following command with the device assigned by the task queue. The test compares indices in order with the original selector and checks Q-B including the rotated tail.

```bash
python3 -m models.deepseek_v4_1_flash_lowlat.index_topk --tp 8 -p a5 -d "$TASK_DEVICE"
```

## Optional TP8 NZ panels

Use `--routed-layout nz` at both compile and run time. This selects TP8 when `--tp` is omitted. The default native layout uses TP2 when `--tp` is omitted. Each layout needs its own artifact and matching weights. Total byte counts are identical, so file size alone cannot identify a layout.

Before loading a real checkpoint, convert the target **and** draft routed weights once per rank using the native packed UINT8 tensors. Align their leading layer and expert axes first. Process large banks in expert chunks to bound host memory.

```python
from models.deepseek_v4_1_flash_lowlat.quant import pack_routed_nz

# Native trailing shapes are [5, 2, 2560, 64] and [20, 320, 128].
nz_w13, nz_w2 = pack_routed_nz(native_w13, native_w2)
# NZ trailing shapes are [5, 2, 2560, 64] and [32, 320, 80].
```

W13 changes byte order within each lane. The fused K=7 kernels prefetch three packed W13 packets using the space reserved for later W2 outputs. K=5 prefetches two packets. Both paths use two buffers for expanded FP8 weights. At K=7, the fused kernels move paired half panels into an earlier wave when they fit. W2 still accumulates experts in the original order.

W2 uses 32 panels of 160 output columns and splits the 320 input rows across two lanes. Both use 16-by-32 FP4 blocks. Keep the existing MX scales, shared weights and KV cache. In the NZ launch, each cluster computes shared W2 after its last W13 panel. Routed W2 waits for all routed activations. The fused K=7 kernels store eight 320-byte activation rows at a 384-byte pitch within each existing workspace slot. Each of the five W13 panels puts its 32-byte MX scale block after the activation bytes of a different row. A single 8-by-352 ND-to-NZ load then places the scales after the ten activation blocks in L1. The K=5 path retains separate loads.

The standalone operator builds its own matching inputs and checks two consecutive MoE calls against Torch.

```bash
python3 -m models.deepseek_v4_1_flash_lowlat.moe_tp -p a5 --tp 8 --routed-layout nz -d 0,1,2,3,4,5,6,7
```
