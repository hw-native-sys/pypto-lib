# V4.1 lowlat decode kernel coverage

The model compiles from PyPTO and the C++ files registered with `@pl.jit.extern`. Build artifacts, generated orchestration and kernel metadata need no edits. The observations below apply to PyPTO `2f2e3290d`, Simpler `0a640a44c`, PTOAS 0.80 and PTO-ISA `b226bae3` on A5.

## Source implementations

| Stage | Implementation | Scope |
| --- | --- | --- |
| Q-A and KV, Q-B and window publication | PyPTO in `qkv_proj_rope.py` | On reuse layers the first mixed launch handles Q-A and KV. After normalization a second mixed launch computes Q-B and publishes KV on separate vector lanes. Other layers retain independent work. |
| Router | PyPTO in `gate.py` | The 384-expert target uses narrower projection tiles and parallel row selection followed by ordered compaction. The draft keeps its own Top3 selection. |
| Shared and routed experts | PyPTO in `moe_tp.py` and `routed_expert.py` | The shared projection overlaps routing. The mixed routed kernel streams expanded FP4 panels to the Cube and combines the results with the shared contribution. |
| Mesh and HC | PyPTO in `comm_mesh.py` | Each rank publishes all outgoing rows before its reducers wait for peers. For six-row HC, each reducer waits only for its own pair of rows. |
| LM head, Markov and rejection sampling | PyPTO in `lm_head.py`, `markov.py` and `sample.py` | TP8 exchanges active logit rows when 64 AIVs are available. Markov reduces panel maxima in parallel. Categorical sampling retains the order of block sums. |
| Sparse gather, index scoring and selection | Existing C++ externs in `sparse_attention.py`, `decode_indexer.py` and `lightning_indexer.py` | The index query projection is PyPTO. The model retains the existing A5 attention and selection kernels. |

## Language and compiler limits

| Area | Evidence or reproduction | Current implementation |
| --- | --- | --- |
| Dynamic while loop with a Cube-to-vector FIFO, code generation failure | A data-dependent vector loop in the mixed Q-B launch produces an uninitialized C++ `auto` declaration for a pipe. The A5 C++ compiler rejects it. | `_publish_lane` scans the bounded token range with `pl.range` and flushes buffered slots in PyPTO. |
| Masked register store in a pipelined loop, PTOAS limitation | Adding `live` as the fourth argument to `pl.reg.store(block_masses, first, sums)` in `_categorical_sample` fails during native object assembly. PTOAS cannot prove alignment for `pto.vmi.masked_store` even though the offset advances in units of 64 FP32 elements. | Allocate 512 FP32 entries, write complete 64-lane groups and read only the 505 valid masses. The gather stays masked. |
| Q-B and index TopK on sibling AIVs, launch interface limit | The mixed extern interface accepts one AIC source and one AIV source. Dual dispatch runs the same AIV program on both lanes. It has no separate slot for an external TopK beside a generated PyPTO vector function. | Refresh layers schedule PyPTO Q-B and the existing C++ selection extern separately. The experimental sibling launch is omitted. |
| Gate reference, Torch code generation | The Torch backend lacks `tile.mrgsort_format2`, so the CPU validation suite skips this emulation test. | Run the compiled `gate.py` case on A5 and compare target Top6 and draft Top3 with Torch. |
| CCU AllGather, experimental host graph | The generated CCU task requests an asynchronous context but its launch descriptor omits `may_defer`. | Use PyPTO mesh puts and completion counters. No change to the runtime descriptors is required. |
| Explicit incore rank-three store and indexed argument to an SPMD wrapper, experimental lowering | Storing a reshaped `[2, 1, 16]` tile can omit one partition size. Passing `x[i]` directly to an explicit incore call in an SPMD context can fail argument mapping. | The mesh uses inline PyPTO helpers. For explicit incore probes use a two-dimensional view and bind the input slice before opening the SPMD region. |

## Resident TP8

The [seven-proposal entry](index.md#resident-tp8-decode-with-seven-dspark-proposals) specializes the 1017 handoff. Its CCEC sources live in `tp8_q8/kernels`. PyPTO can compile a reusable header as a standalone entry or include the same implementation in `layer_chain.cpp`. The MX activation variants select different layouts at compile time.

The CPU evaluates PyPTO's tensor views and records the dependencies between tasks. Each decode step uses 11 mixed layer launches, each with 32 Cube blocks and 64 Vector lanes. A launch covers up to six layers. The final four target layers run together and save the three intermediate DSpark inputs before reusing the residual buffers.

Simpler places the device kernels after the host orchestration library in the decode package. The linker pads the library so that the indexed layer's Vector entry starts at byte 16 modulo 128 relative to the start of the library. The window and draft entries follow it. Check the packed offsets after changes to either head. Moving identical code changed the measured attention time on A5.

The first two target layers and the draft chain start by quantizing their inputs. The other eight launches start with a new set of attention indices. All three entry points compile from `layer_chain.cpp`. Within a launch, the preceding W2 epilogue normalizes the next input while the Cubes stage its weights. Only an index projection also needs a BF16 copy of these normalized rows.

For Q_A and KV, MTE1 fills both L0B banks from the staged weights before MTE2 waits for the activation. Each bank holds a 512-by-64 FP8 panel and has its own MX scale address. The first two matrix multiplies use these panels directly. Later panels keep the same two-bank rotation and wait for their preceding multiply.

On the 30 interior target layers with reused indices, the 28 Q_A and KV Cubes also stage the first 512 rows of Q_B during the preceding W2 exchange. Each Cube reserves the top 64 KiB of L1 for this input. Q_A and KV use the first 412.5 KiB. After their final reads, the remaining 768 rows and MX scales reuse the low part of L1. An MTE1-to-MTE2 event releases the high region to the selected keys after both leading K256 panels have reached L0B. The four HC Cubes retain six 64 KiB weight pages and four 32 KiB activation pages. They load Q_B after their HC projection completes.

In the indexed layer entry, each HC Cube fetches eight FP32 rows for every residual panel. Sinkhorn reads only these rows. The ND-to-NZ transfer keeps the 16-row physical stride in each activation page, so the K256 reads and the partial sums use the original addresses and order. The initial window and draft entries keep their own 16-row transfers.

The last launch runs all three draft layers. At each transition the Vector lanes keep the collapsed W2 result in UB while the Cubes load the next projection weights. Each draft attention call publishes seven KV rows and retains its three ordered 64-key reductions and original query masks.

The launches that precede layers 2, 8, 20, 24, 28, 32 and 36 also prepare the next index query. The Vector lanes keep the collapsed W2 result in UB while the Cubes prefetch weights into L1. They compute the next normalization, Q and KV projections, HC mix and index projection before the launch ends. Layer 14 prepares its query after Engram. Score computation and top-k selection retain their own tasks.

For resident TP8, `index_score.cpp` scores the visible history at layers 2, 8, 14 and 20. The last nonempty row determines the largest visible length. When row seven has no visible keys, the kernel also reads the earlier lengths. A block can combine consecutive physical pages into one 256-key transfer if the key and scale strides are dense. Otherwise it follows each page ID. The final tile clips its writes to the visible prefix.

The Cube keeps the eight queries and their MX codes in L0A. It rotates eight L1 key slots, two L0B slots and two 128 KiB FP32 accumulators. Each 128 by 256 product covers four query rows of 32 heads. FIX applies ReLU and BF16 rounding and sends the whole product to one Vector lane. The two lanes alternate, each using two 64 KiB receive buffers. A lane returns a buffer after reducing both halves in the original head order. Four separate output slots cover pending stores.

At layer 20, the attention and candidate-pool selectors share a score producer and write separate outputs. The host assigns 16 Vector lanes to each selector so they can run together. Each selector covers eight live rows and the eight padding rows.

Layer 20 builds a single C1A run plan for the next four index refreshes. The plan, candidate block IDs, page table and visible lengths are valid for one decode step. For a sparse pool with capacity for 2,048 blocks, `reindex.cpp` assigns four mixed blocks to each of the eight queries. Each worker validates up to 512 block IDs and expands each block's visible count into a mask for its eight keys. This preserves partial final blocks and rejected pages.

At layer 24 the two Vector lanes gather the FP4 payloads and MX scales into one 8.5 MiB tensor per rank. The Cube can start each 512-key panel once both lanes have published their halves. Layers 28, 32 and 36 read the same panels. All four layers score their own queries with their own weights and run the same local and global top-k selection. The next step builds a new plan and refills its own panels. Dense or smaller pools use the existing paged scorer.

At layers 24, 28, 32 and 36, Cubes 25 and 26 project the 32 index head weights during query normalization. Each Cube forms four FP32 partial sums, with four K320 products per sum. Its first Vector lane adds the four partials in order and rounds to BF16. The two bound views for the weights and result live in the index query record. This removes two standalone tasks per rescore.

Layers 2, 8, 14 and 20 also update the compressed cache. In `pool_eight.cpp`, each of four Cubes shares L1 with two Vector lanes. Each lane normalizes one row, sends it to L1 in BF16 and writes its compressed cache entry if the slot is live. The Cube projects both 512-column rows to 128 columns and sends one row back to each lane through FIX. The lanes then normalize, rotate and pack the index keys. This removes two task boundaries per update.

For C2A, the first lane reads the previous row from the ring before writing the replacement at the same offset. A lane without a live pair still participates in the two L1 and FIX handoffs. C2A cache magnitudes use strict thresholds. C1A cache magnitudes and both kinds of index keys round E2M1 ties to even.

At all eight index refreshes, the following launch starts by gathering the selected keys while the Cubes project Q_B. Attention and both output projections run in that same launch.

The indexed entry reserves L1 from 192 to 320 KiB on the sliding-window Cubes. Q_B can keep reading its weights below that range while its two Vector lanes stage the window. Each decode pass converts all 256 E4M3 codes through FP32 to BF16. Two registers hold their low and high bytes. Each lane looks up and interleaves the bytes before applying the per-group scales.

On the 30 layers that reuse indices, lanes 32 through 37 take over the Q normalization and KV publication work of the first three window pairs. A full causal window has at most eight rows from the current step. Each window lane can stage the first 56 of its 64 keys while the KV writers finish. The final eight wait for publication. Partial windows and mappings outside the two-page fast path use the original read after publication. Both paths keep a 65-row pitch in UB and a 128-row pitch in L1.

MTE1 fills the first two 32 KiB key panels in L0B while MTE2 reads Q. The Vector lanes retain scaled FP32 scores and publish the window peaks before forming the probabilities. The first panel has no predecessor and can run while MTE2 collects the other peaks. Subsequent panels take the maximum over their predecessors in order. The masks, BF16 probability rounding and five online updates are unchanged.

Every WO_B and W2 reduction in the layer chains uses the same four-row, 160-column tiles. FIX sends the FP32 WO_B result straight to the two Vector lanes next to the Cube. The lanes round once to BF16. W2 uses the same rounding after the last expert addition.

Each lane attaches the exchange epoch in registers and sends its tile to one reduction owner. Eight lanes on that rank read the same group of eight contributions. Each accumulates in rank order in FP32, rounds to BF16 and sends the tile to a different rank. The standalone PyPTO exchange retains its complete-row transport.

Within each group of eight senders, the destination is the lane number XOR the group number. Applying the same XOR on the owner recovers the original producer. Both the first send and the return use an MTE3-to-MTE2 event before the local receive loop. This orders each lane's own transfers. The tag checks still establish arrival from the other ranks.

Each aligned 32-bit word holds the BF16 value in the low half and an eight-bit epoch and its complement in the high half. Each valid tag has exactly eight bits set. Both stages AND the expected tag with the words in the local copy used for computation. A different tag or a cleared word removes at least one expected bit. Each rank has a 160 KiB slot in each of two pages. In the upper eight rows, the owner receives eight adjacent 2560-byte contributions in rank order. The mesh window starts 1088 bytes into a 4 KiB page, so an offset of 3008 bytes into that half aligns the 20 KiB read to a page boundary. The lower eight hold the replies, starting 192 bytes into the slot. A 2816-byte stride keeps the 2560-byte replies aligned to 256 bytes. The intervening exchange protects each page before reuse. The draft sends all tiles and excludes the padding row from the HC update.

Each receiver checks four vectors at a time with two independent accumulators. The Vector pipe starts the HC update on that same local copy while the scalar pipe reads the check result. On a mismatch, MTE2 reads another copy into a second UB buffer while the previous update finishes. A Vector event protects the shared output buffers before the next attempt. Only a successful check and a completed HC update allow MTE3 to publish residuals and statistics.

The reduction owner interleaves two 64-element vectors. Each vector sums the eight ranks in the same order. For a given sender, combine both tag vectors before updating one of four independent accumulators. Merge those four before testing the tile. This lets the tag checks overlap the floating-point sums and checks both input vectors even with the sender loop unrolled.

The four HC outputs share a residual tile. The Vector lanes interleave their multiply-add chains and sum the results in the original order. During normalization, one vector computes the MX exponents for two independent groups of 32 values. Each group retains its own maximum and exponent.

Inside a layer chain, each 256-column tile contributes two FP32 sums of squares. The eight producers each have a 32-byte region in the 256-byte row. Each pair of adjacent lanes handles 1,280 columns, the same span as eight consecutive replies. The even lane takes 512 columns and the odd lane takes 768. Their four and five input tiles overlap at the 160-column tile containing the split. Both reads stay within one rank slot. The even lane writes two pairs of statistics and the odd lane writes three. The reader deinterleaves the pairs and removes the unused slots in column order. A boundary with an external reader keeps the 16-float stride for each tile.

The fold and normalization stores follow a Vector-to-MTE3 event. At the four handoffs on tags 1, 2, 5 and 6, each Vector lane posts the FFTS signal on that same store pipe. For both residual folds, MTE2 waits for all producers before reading the row statistics and releasing the Cubes that consume the residual planes. The padded draft row and a fold without a following reader wait on the scalar pipe. A separate Vector-to-scalar event protects the control register restore.

For each target token on layers 2 through 39, two of the four Cube blocks load WO_A weights during attention. The other two load WO_B first. Each block can read the first two value tiles before the softmax probabilities arrive. The Vector lanes publish the five sets of softmax statistics before the last attention products finish. They fold the denominator with the sink during that wait and combine the numerators in their original order once the products arrive.

All three attention paths use the same handoff between the output projections. Each of the 16 WO_A Cubes sends its eight rows of 64 FP32 values to its first Vector lane. That lane rounds to BF16, quantizes the two 32-column groups per row, and writes all 16 exponents in one transfer. It acknowledges both stores before the Cube joins the WO_B barrier. The draft still ignores the padded eighth row.

On the indexed path, WO_A starts with the first 512 activation channels while MTE2 fetches the other 3,584. The first two weight panels already occupy L0B. When the last WO_A multiply releases those panels, MTE1 can stage three 128 × 160 panels for WO_B while Vector finishes the handoff. The three buffers use 60 KiB of L0B. The final panel uses MX bytes 2,560 through 3,199. A new load waits for the last multiply that read the same panel.

WO_B reads all activation scales and the first 256 channels before starting its first two products. MTE2 fills the remaining 768 channels concurrently. The two L0A loads retain the scale gap between consecutive K128 products. All eight products accumulate in order.

The target and draft read the input embedding locally. A single 16-lane lookup processes both Engram banks for the eight target positions. Each lane decodes its three 256-column shards, rounds to BF16, then computes the projection's MXFP8 values and 24 group scales. No scale group crosses a rank boundary. This removes the intermediate BF16 exchange and two quantization launches.

The lane packs the 768 value bytes and 24 scale bytes into an 896-byte record. Each pair of bytes travels with the one-based step in the captured group and its complement. After checking the tags, the receiving lane copies the shards in rank order into the projection's two input tensors. The eight padding rows have zero payloads and E8M0 code 105, matching the original quantization floor.

The first lookup in each replay is the first place the eight ranks must meet after their separate host submissions. Its timeout allows 250 ms for a late submitter. After the first step, the previous replica vote bounds arrival skew and the lookup uses a 10 ms timeout. A matching snapshot is consumed as soon as it arrives. A timeout still vetoes the receipt.

The Cube entry in `engram.cpp` projects the same 16 rows in 25 independent tiles of 128 output columns. Each Cube holds the input and group scales in L1. It rotates three 1,024-row weight panels through L1 and accumulates each panel in four consecutive K256 products. FIX rounds the result to BF16. The Calendar cost for this projection comes from the time a Cube spends on one tile.

The first target layer starts after its Engram projection. During the query and KV work, 28 free Vector lanes send that projection in 4 stripes per peer. They preload their stripes while the Cubes produce Q_A and KV. After all local sends finish, seven lanes notify one peer each. During sliding-window attention, 16 lanes gather the 16 rows in rank order. A timeout sets the local flag checked by the final replica vote. The second projection keeps separate publish and gather tasks. Each gate waits for both its gathered data and its incoming residual.

At the end of each step, Vector lanes 56 through 60 have no draft rows to compare. They check for missing Engram or vocabulary shards before resetting five local signal arrays during the replica check. All lanes finish their writes before the next step can start.

The router stages its first two BF16 weight blocks in L0B while the shared experts stage their own FP8 weights and MX scales. These loads precede the wait on tag 6. After that signal, the router loads its eight BF16 rows in five K1024 slices. Each slice releases two consecutive K512 multiplies as soon as its data reaches L1. All ten multiplies retain their original accumulation order and rounding points.

The router and shared projections publish their last FIX stores on tag 8. HC has a separate rendezvous on tag 9. The four HC Cubes contribute to tag 8 before starting their projection and the other Cubes contribute to tag 9 before theirs. Top-k can therefore start while the HC planes are still being written. The Vector lanes wait on MTE2 before reading the projection outputs.

During the gate projection, eight Vector lanes preload the router bias. Each lane interleaves the polynomial for two panels of 64 experts, preserving the order of the terms within each panel. A tree finds the maximum, and ties go to the lowest expert ID.

Each layer has a private compact expert list. Cube and Vector lanes invalidate the list's scalar cache lines before requesting W13 weights. The first token can still supply its guaranteed expert IDs through a separate input. The scan publishes the complete list, coefficients and count on FFTS 15. Each Cube waits for both Vector acknowledgements before using the compact list. The one-use expert count is read directly from device memory.

The first token selects six distinct target experts or three draft experts. Its choices keep their positions during token-ordered compaction. The first 27 target groups or nine draft groups can therefore start W13 during the scan. Each group loads the associated MX scales, expands three weight packets and runs the first twelve K256 matrix multiplies. The Vector lanes refill the first two raw pages with the two remaining packets of that job. The order of expert accumulation stays unchanged.

In the indexed target layers, W13 retains three compressed UB slots and three event IDs. Expanded 128 KiB packets alternate between L1 offsets 256 KiB and zero. The producer of packet `k` waits for the last MTE1 read of packet `k - 2` before overwriting its page. This applies to the third packet of the initial job as well. In the three-page sliding-window and draft paths, the Cube releases the third page only if another job follows.

Build the weight packer and the decode program together. Before decoding, the packer interleaves two 32 KiB ranges in place in strips of 8 KiB. For a full W13 packet, Vector lane 1 expands the first two K256 panels and lane 0 expands the next two. Each lane transfers a contiguous 64 KiB to L1. The Cube waits for each half at its first use and releases the whole packet after its final read. Lane 0 also computes SwiGLU. A packet joining the tails of two experts retains the original interleaved layout and waits for both lanes before the first multiply.

Each Vector lane expands two E2M1 values per byte. It looks up the low nibble while integer operations reconstruct the high nibble. For magnitude code `m`, codes 0 and 1 produce E4M3 magnitude bytes 0 and 48. Codes 2 through 7 produce `48 + 4 * m`. Copying the original sign bit preserves negative zero. The packed weights, MX scales and global tensor shapes stay unchanged.

During routed W13, the Cube keeps the first 2,048 activation channels in L0A and rotates the remaining packets through the other half. It loads the next expert's MX scales while the current projection runs. The single-destination FIX transfer to Vector lane 0 performs the BF16 rounding of both accumulated projections. SwiGLU expands those values to FP32 before clipping and applying the activation.

Lane 0 applies the routing weights and rounds the eight rows to BF16. Each row has two independent groups of 32 columns. The lane keeps all eight rows in registers and interleaves the absolute maxima so the first eight values cover the lower halves and the next eight cover the upper halves. It computes the 16 MX exponents together, then uses each group's own exponent to quantize its values. This also preserves separate scales when the two halves belong to different experts.

After the final job has copied channels 3,072 through 4,095 to L0A, the shared W2 input and weights can occupy the first 64 KiB of the old L1 activation. The shared projection starts while the Vector lanes finish the last activation. Both lanes acknowledge completion before the shared result is published.

W13 alternates two 20 KiB L1 banks for its weight scales. After MTE1 finishes reading the other bank, the last job uses the free space for the first three W2 scale blocks. A group with no W13 job uses bank zero. W2 keeps all six 1,600-byte scale blocks in the selected bank and reuses each one only after both 80-column reads finish.

The Cube drains the W13 pipelines before W2 reuses L1 storage. Both Vector lanes of an active group wait for the W13 release on MTE3 and acknowledge on the same pipe. On lane 0 this orders the acknowledgement after the last activation store. A local MTE3-to-Vector event protects the upper expansion buffer when W2 installs its FP4 lookup table. The Cube waits for both acknowledgements on FIX. This lets MTE2 start reading an already released prefix while the last activations are still in flight.

Each Vector lane that handled a W13 job expands the first two W2 weights in the retired W13 buffer. With at least 15 active slots every group has both inputs. Both lanes wait for FIX 12 and send their first halves before the final SwiGLU. Lane one appends the 5 KiB zero stripe to its 22.5 KiB payload. The second weight starts at 27.5 KiB, keeping both expanded inputs inside the original 50 KiB. The W2 loop still returns the input and expansion credits. Shorter waves publish from the regular loop, and groups without W13 work also expand their weights there.

Each routed W2 matrix has 288 live channels and 32 zero channels. The first expert initializes the last 32 channels in both 80-column halves of L0B. Later experts overwrite only the live channels. All matrix multiplies retain K = 320, the original MX groups and the same FP32 accumulation order.

In the indexed target layers, W2 uses six logical slots and eight physical weight pages. Four 50 KiB pages start in each 256 KiB half of L1. The activation slots start at 200 KiB. A writer for slot `i >= 6` waits for both 80-column reads of slot `i - 6`. This also protects the last two weight pages, which overlap the shared expert. Its last MTE1 read precedes either of the first two releases.

The six FP32 partial results in UB use a 5,376-byte stride. Each adjacent pair starts on opposite banks. A further 256-byte gap places the accumulator on the opposite bank from the first member of every pair. FIX, the pairwise reduction and the odd tail use the same placement.

The Cube reads two consecutive W2 inputs together, with two sets of six 5 KiB panels in L0A. The 160-byte input scales have a 320-byte destination stride. The second transfer event covers both inputs. An unpaired final expert uses a single transfer.

In a layer chain, the first W2 reads can use the prefix completed by all 32 W13 workers. With 15, 22, 29 or 36 distinct experts, the first one, two, three or four complete waves make 7, 14, 20 or 28 slots available, respectively. The third wave ends before the paired tail of the next expert is ready. MTE2 waits for this prefix and then waits for all remaining activations at the first uncovered slot. Below 15 experts the first read waits for all activations.

The layer chain advances the Vector buffers once per iteration, including the drain. W13 has three input pages, five packets per job and a two-packet lead. It keeps both job IDs across a packet boundary. W2 has six input pages and a five-packet lead. If the reader is on page i, the unpacker uses page i + 1 and the accumulator consumes page i + 2, both modulo six. The Cube schedule and the order of FP32 additions stay unchanged.

For greedy decoding, the target and draft heads move FP32 projection results from L0C into UB. Vector lanes round to BF16 before comparing target logits or adding the recurrent draft scores. Ties select the smallest global vocabulary ID. The draft head performs all seven dependent Markov iterations and publishes one-hot proposal distributions.

### Projecting the draft context during verification

The input to the three draft KV layers consists of the captured target rows from layers 36 through 38. These rows are available before acceptance. The Vector lanes quantize all 15,360 columns while the Cubes project the verification logits. After sending the logits to UB, twenty Cubes per rank project 32 columns apiece. Each rank owns 640 of the 5,120 output columns, with the full K reduction on one Cube.

The two heads use the same CCEC implementation in `draft_exchange.hpp`. Two Vector lanes per token send the BF16 shard to the eight ranks. Both lanes check every word in their local copy before computing RMSNorm. Each quantizes half the row and writes the MX data and scales used by all three KV projections. Sixteen other Vector lanes can prepare the accepted rows and the positions of the seven new queries concurrently.

The exchange uses the unused end of the Markov window. Its ticket is the one-based step within the recorded group. Slots 1 through 8 remain distinct across the boundary from one group to the next, even when a request restores a previous token position. A missing shard marks a fault for the final vote.

### Full-distribution sampling

`sample_target.cpp` projects each rank's vocabulary shard and rounds the logits to BF16. The rank sends each segment once to the rank that owns its verification row. That owner uses all 64 Vector lanes for one distribution. It sends each peer a single 64-bit value containing the position ticket, decision flag and chosen token. The eight rows belong to the same request.

The target accepts a proposal with probability `min(1, p / q)` using the stored proposal distribution `q` and filtered target distribution `p`. On rejection it samples from the normalized positive part of `p - q`. If all proposals match, the eighth target row supplies the next token. The proposal, acceptance, correction and target draws use distinct counter domains from `sample.py`.

`sample_draft.cpp` keeps one Markov weight shard in L1 and the local projection in UB for seven dependent draws. Each draw feeds its actual token to the next iteration. At positive sampling temperatures the ranks exchange the combined FP32 scores. Seven groups of eight Vector lanes then normalize the distributions directly into the proposal state. Both heads preserve the order of the twenty 8-by-808 tiles and the eight partial sums. A missing score shard or decision sets a fault before the final replica vote.

For temperatures below the model's `1e-5` threshold, the same kernels select the lowest token ID that attains the maximum. The target row owner reduces 64 consecutive vocabulary intervals. The projection still rounds to BF16 before adding the Markov adjustment in FP32.

In each Markov round, the 32 panels on a rank first publish their local winners. Together they cover 16,160 tokens, including the 288 valid entries in the last panel. Eight Vector lanes select the same rank winner and each sends a single 64-bit record to one peer. The record carries the FP32 score, a 17-bit global token ID and a 15-bit generation. The odd lanes wait for all eight rank records, apply the same tie rule and feed the next vocabulary lookup directly. One lane also saves the selected ID. Each draw has separate inbox lines. The last round synchronizes all local readers before clearing the lines for reuse. After the seventh draw, the kernel publishes the full one-hot distributions and confidences for the next verification step. A runtime temperature change can switch the same program back to probability sampling.

`sampling.hpp` shares temperature scaling, nucleus filtering, top-k and categorical sampling. Eight groups probe different cutoffs for the same row. Each probe accumulates the 640-element segments in the original FP32 order. Masked updates count the included values and track the smallest included and largest excluded values. A top-k probe only sums integer counts, so its lanes can accumulate independently before the final reduction. These neighbors tighten the next search interval without skipping a possible cutoff.

A top-k probe that includes exactly k entries can keep them all. A top-p probe that reaches the requested mass can do the same for a single entry, or for two entries when the largest probability alone falls short. Once the search bounds meet, a passing set with exactly one more entry than the failing set has a unique boundary token. These counts are exact in FP32 for all 129,280 vocabulary entries. The two searches use separate scratch buffers so that an early top-k writer cannot overwrite a nucleus probe still being read.

A passing nucleus of n entries can also stop if no proper subset can reach top-p. Let S be the passing FP32 mass and m the smallest included probability. For n up to 512 and S at most 9/8, test `S - m + n * 2^-20 < top_p`. Every partial sum in the full reduction is bounded by S because all terms are nonnegative. The exact sum is at most `S + (n - 1) * 2^-22`. Even with the error of a second reduction, all subset sums remain below 2. The margin covers the `n - 1` additions of the full sum, at most `n - 2` additions of any proper subset and the two FP32 operations in the comparison. An integer times this power of two is exact. When the bound is inconclusive, continue probing and resolving ties.

For remaining cases, two teams compute the mass strictly above the cutoff and the statistics for ties in parallel. A bit per pair of 640-token blocks marks which pairs contain ties. The scalar pass visits these pairs in vocabulary order and retains the original FP32 addition order. Each of the 64 workers owns three or four blocks for the final filter and draw. If a top-k pass may still remove a live token, the preceding top-p pass updates all eight copies of the row.

For a draft row with nucleus filtering, each of the 64 workers contributes the FP32 sums for its three or four blocks at their original vocabulary positions. Each probe team computes its transformed scores while the block sums travel to the readers. All teams still add the 202 block sums in the same order.

A token with probability greater than one half that reaches top-p is the unique nucleus member. The draft head tests this using the original FP32 denominator before dividing the entire vocabulary. Only workers for the winning residue search their assigned blocks. The worker that finds the peak publishes its ID. The head stores the resulting one-hot row alongside the other proposal distributions. Later draws use their own counter positions.

If the number of tokens at or above the nucleus boundary fits top-k, the second filter has no effect. For top-k from 1 through 128, bit masks let the scalar sampler skip exactly zero masses while still visiting every positive mass in order.

The native runner waits briefly for HBM from previous jobs to become available. All eight ranks reserve their tensors before any rank uploads its weights. Each rank binds its tensors and peer windows once per recording and uses the default Simpler static calendar.

Each layer chain declares its private workspace and shared outputs as ordinary `INOUT` tensors. It registers the base of each allocation it reads through the layer table with `IndirectTensorInput`. Simpler plans their lifetimes and returns the addresses during each prepare. The host adds each view's byte offset to its base and uploads the resulting table before capture. The same read-only table stays alive for every replay of that recording.
