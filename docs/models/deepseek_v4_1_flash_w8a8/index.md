# DeepSeek V4.1 Flash W8A8 Prefill and Decode on A3

The Prefill and Decode forward operators each compose 40 layers on 16 A3
devices (EP16, with TP1/DP16, TP2/DP8 or TP4/DP4). Callers supply prepared rank-local weight tensors,
quantization scales, packed request metadata and paged cache buffers. Prefill
supports six attention modes. Decode has separate encoder and decoder schedules.

## Development priorities

- Performance target: run one distributed dispatch per prompt chunk and one
  per subsequent token, reusing rank-local weights, communication windows
  and cache allocations.
- Compatibility requirements: preserve the W8A8 checkpoint layout, six
  Prefill attention modes, Decode layer roles, DP4/TP4/EP16 ownership and
  the seven shared cache buffers.
- Deferred performance work: measure end-to-end timing and tune kernels on
  an allocated 16-device group.

## Forward inputs and validation

Use `l3_prefill_fwd` and `l3_decode_fwd` with the tensor shapes, dtypes and
layouts in their signatures. Keep the cache allocations across dispatches and
map each active request to its own physical pages. The default Q-A and KV
projection weights use INT8. For prepared BF16 projections, call
`config.configure(input_dtype="BF16", rms_norm_eps=...)` with the source
model's epsilon before importing either forward module.

For L3 parameters declared as `pl.Array`, bind one tensor per worker in
rank order. Each element keeps its local shape and layout, including the
matrix dimension of an NZ weight bank. For CPU-backed arrays such as
Host logits, allocate shared storage before worker initialization and
keep the per-rank views alive until the dispatch completes. Page tables
and sampling inputs declared as `pl.Tensor` keep their leading rank axis.

For a packed Decode graph, set `tp`, `request_slots` and `decode_capacity`
in the same configuration call. The supported capacities are 16, 32 and
80 rows. TP2 with four slots and TP4 with eight or sixteen slots use transposed NZ
routed weights. The default TP4 graph uses ND routed weights. For W4A8
checkpoints whose target routed experts use symmetric per-output-channel signed
INT4 weights, pass `routed_weight_dtype="I4"` to `config.configure(...)` before
importing the forward modules, and pack each target routed projection
(`routed_w1`, `routed_w2`, `routed_w3`) with `quant.pack_projection_int4_zn`
(or `quant.pack_projection_int4_nz` for `[K, N]` inputs) into L0B Zn INT4
fractals followed by trailing FP32 `8 * sum_k(W)` bias rows (`ND` storage
shape `[N_LAYERS * N_LOCAL_EXPERTS, (N // 16) * (K // 64) * 2 + (N // 64), 256]`,
INT8); shared experts and DSpark drafter routed experts remain INT8. Allocate
eight state slots per state block. The target forward entries accept a
tap-row map and a BF16 output buffer for taps from layers 37, 38 and 39.
Ordinary Decode omits the tap tasks. To compile a DSpark target Decode graph,
pass `capture_decode_taps=True` to `config.configure` before importing the
forward operators. Build and store the two Decode artifacts separately.
Prefill and tap-enabled Decode skip rows with negative tap-row indices.

For long contexts, use `utils.sliding_page_table(history_table, slots,
chunk_capacity)` to get the window block table and its per-slot stride.
Pass the returned table to `utils.window_metadata` and keep each request
in the same slot across Prefill and Decode. When `sliding_page_table` remaps
physical pages, size the window cache for `slots_per_dp * stride + 1` pages.
If the history table has at most 128 columns, returned page IDs remain
physical IDs. Allocate at least one more page than the largest returned ID,
including any sentinel ID.
Size the compressed history pool with
`utils.history_pool_size(history_pages, slots_per_dp, budget) + 1`.
Reserve the sentinel page in both pools. Compressed and Indexer tables
continue to address the full history.

Use four equal history banks for direct Prefill-to-Decode reuse. A
dedicated Prefill worker may use five equal banks for compressed KV,
Indexer K and their scales. Each C2A source occupies one of the first
three banks. C1A spans the last two as one contiguous region. Transfer
each source by logical page into Decode's own buffers and page tables.
Flattening all five banks would change the offsets Decode computes.

To prepare Engram lookup rows, use `engram_token_windows` with the
compressed tokens for each request, its preceding tokens and the compressed
padding ID. Concatenate requests in graph row order and call
`engram_hash_rows(recent, multipliers, primes)` with the model's INT64 hash
parameters. The result has shape [layer, token, hash column]. Pass it to
`prepare_engram_wave` for Prefill. For Decode, gather the selected rows
for each layer and flatten the hash-column and head dimensions into
`engram_lookup`. Use `dequantize_engram_rows` for INT8 table rows with
group-32 FP32 scales.

For dense Prefill Engram inputs, fill `engram_lookup` and set the first
element of `engram_inverse` to zero on each rank. For compact inputs under
`ENGRAM_STORAGE="host"` (default), supply unique BF16 rows in
`engram_unique`, set the first inverse element to the active token count
plus one, and append the dictionary row indices in layer, token and
hash-head order; Prefill restores the active lookup and zeroes its padding
before the first layer. When `ENGRAM_STORAGE="device"`, Prefill skips
compact restoration and expects dense `engram_lookup` populated ahead of
`l2_prefill_fwd` by `engram_device.l3_device_lookup`.

The optional K=5 DSpark path exposes separate entries for context
publication (`l3_context`), the three draft layers (`l3_drafter`) and
Markov sampling (`l3_markov`). The caller owns the drafter's KV cache
and supplies its prepared weight tensors. Use a separate TP4/DP4/EP16
single-request graph with the checkpoint's BF16 Q-A/KV format for DSpark.
Use `utils.draft_metadata` to build the drafter inputs and `utils.accept`
to select the verified prefix and the next token. After acceptance, publish
target taps for committed rows through `l3_context`, starting at the old
anchor position. Bind the target's rank-local `target_hidden` array as
`taps` and use the same resident array for `cache` and `l3_drafter`'s
`draft_cache`. Wait for publication before the next `l3_drafter` call.
Do not publish taps for draft rows that were not committed.

For TP1/DP16/EP16 and TP2/DP8/EP16 DSpark K=5 decoding,
`decode_fwd_dspark.l3_decode_fwd_dspark` fuses in-graph slot seeding
(`dspark_apply_seeds`), drafter proposal, batched Markov recurrence, target
verification, on-device Engram hashing and lookup
(`engram_device._lookup_rows_hccs`), local TP1 or TP2-all-gathered
greedy/stochastic rejection sampling, acceptance, and accepted-context KV
publication into a single L3 dispatch. Configure
`config.configure(input_dtype="BF16", tp=1, decode_capacity=16|32,
capture_decode_taps=True, engram_storage="device")` (2 or 5 active requests per DP step)
or `config.configure(input_dtype="BF16", tp=2, decode_capacity=16|32|80,
capture_decode_taps=True, engram_storage="device")` (2, 4, or 12 active
requests per DP step) before importing `decode_fwd_dspark`. TP1 can keep up to
32 resident state slots on the 32-row graph. TP2 can keep up to 64 on the
80-row graph. Use `slot_ids` to map each active row group to a resident slot.
Active request `req` occupies
fixed slices `[req * 5, req * 5 + 5)` in the proposal slab and
`[req * 6, req * 6 + 6)` in the verification slab, so callers must pass
slot-end row spans (`(last_active_req + 1) * 5` and `(last_active_req + 1) * 6`,
or `0` when idle) in `propose_num_tokens` and `attention_num_tokens`. When `tp=2`, both peers in each TP2 group must receive identical per-slot
request mappings, `propose_num_tokens`, `moe_num_tokens`, and
`attention_num_tokens` so that `_project_tp_vocab_active`,
`decode_tp_output_post`, and `prefill_ffn_restore` enter or skip TP collectives
symmetrically; target rejection sampling runs on `tp_rank == 0` using that
peer's sampling parameters/seeds and broadcasts `target_sampled_ids` across the
TP2 pair before `decode_accept_greedy` so both peers commit identical prefixes
and slot state.

For device-side embedding lookup, `input_pack.l3_input_pack` gathers rows from
a dynamically sized `embedding` table (`[EP_SIZE, VOCAB_DYN, D]`, BF16) and
initializes identity `pre_mix`. Both `l3_prefill_fwd` and `l3_drafter` allocate
32-byte-aligned route buffers (`ROUTE_WIDTH = 8` / `GATE_TOPK = 8`) while
writing `TOPK` (`6` for target, `4` for drafter) valid columns; their writable
parameters follow `In -> InOut -> Out` order.

The executable entries use deterministic synthetic inputs. From the repository
root, set `PYTHONPATH` and pass one allocated A3 device to each command.

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
model=models/deepseek_v4_1_flash_w8a8
python "$model/prefill_fwd.py" -p a2a3 -d "$TASK_DEVICE"
python "$model/decode_fwd.py" -p a2a3 -d "$TASK_DEVICE"
python "$model/lm_head.py" -p a2a3 -d "$TASK_DEVICE"
python "$model/engram_device.py" -p a2a3 -d "$TASK_DEVICE"
python "$model/decode_metadata.py" -p a2a3 -d "$TASK_DEVICE"
```

Prefill checks hidden-row replay, tap capture and two successive packed cache updates.
Decode checks cache addressing and TP1 output selection. With sixteen allocated
devices, pass their comma-separated IDs to `decode_fwd.py -d` and use
`--drafter` for the synthetic five-row TP4 case, or `--golden-data DIR`
to replay a four-request TP1 Decode capture in the golden harness format.
The LM head checks greedy sampling against Torch, including ties across
vocabulary chunks. To validate the full distributed LM head, pass all 16
allocated device IDs as a comma-separated list to `lm_head.py -d`.


### A3 numerical CI

The ordinary A3 device job runs the following entries with the allocated IDs
passed via `-d`. The collective cases each use one TP2 group.

| Entry | Devices | Reference check |
| --- | ---: | --- |
| `decode_moe.py` | 1 | TP1 RMSNorm, BF16 rounding, top-k expert IDs and routing weights before EP dispatch |
| `prefill_cp_allgather.py` | 2 | Contiguous shards on both ranks, including a partially filled tile and zero padding |
| `prefill_c2a_reuse.py` | 2 | Standalone compressed row selection, attention, residual, window bytes and scales |

Decode MoE defaults to device 0 for manual runs. Use `--compile-only` for graph
generation or `--prepare` for binaries. Neither mode validates device results.
Distributed execution requires all 16 allocated IDs. The standalone C2A reuse
entry takes one TP group, with inputs before writable buffers and returns in
buffer order. The full Prefill graph uses a separate attention path.
