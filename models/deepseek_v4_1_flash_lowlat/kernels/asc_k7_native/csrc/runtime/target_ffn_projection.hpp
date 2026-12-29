// Target H0 only. Shared uses [0,82.5) and [240,405) KiB until
// completion. Gate retires its first panel to L0B before loading FFN weights.
#pragma once
#ifdef __DAV_CUBE__
namespace dsv41_k7::runtime::ffn_projection {
using namespace dsv41;
constexpr int K = 640;
constexpr int N = 24;
constexpr int Pitch = 32;
constexpr int WeightBase = route_c::FfnWeight;
static_assert(K * kNumClusters == kHiddenSize * 4);
static_assert(WeightBase >= route_c::InputScaleBase + M * kHiddenSize / Group);
static_assert(WeightBase + K * Pitch * sizeof(float) <= route_c::SharedL1);
static_assert(M * K * sizeof(float) <= WeightBase);

using X = Tile<TileType::Mat, float, M, K, BLayout::ColMajor, kStepRows, K, SLayout::RowMajor, 512>;
using W = Tile<TileType::Mat, float, K, Pitch, BLayout::RowMajor, K, N, SLayout::ColMajor, 512>;
using Result = TileAccCompact<float, M, Pitch, kStepRows, N>;
using Args = const __gm__ int64_t *;

__aicore__ inline Args linear(uint64_t address) {
    const auto &packet = *reinterpret_cast<const __gm__ TargetOneHop *>(address);
    const auto &hc = *reinterpret_cast<const __gm__ resident::HcProjectionPacket *>(packet.coeff);
    return reinterpret_cast<Args>(hc.linear_args);
}

__aicore__ inline __gm__ float *data_at(Args args, int i) {
    auto *view = reinterpret_cast<const __gm__ Tensor *>(args[i]);
    return reinterpret_cast<__gm__ float *>(view->buffer.addr) + view->start_offset;
}

__aicore__ inline void preload(Args args, int owner) {
    W weight;
    TASSIGN(weight, WeightBase);
    using Shape = TileShape2D<float, K, N, Layout::DN>;
    using Stride = BaseShape2D<float, 4 * kHiddenSize, N, Layout::DN>;
    GlobalTensor<float, Shape, Stride, Layout::DN> src(data_at(args, 1) + owner * K);
    TLOAD<TLoadL2Hint::NotAllocKeep>(weight, src);
}

template <int Offset, int Width, int Bank> __aicore__ inline void step(X &x, W &w, Result &out) {
    static_assert(Offset + Width <= K && Width * Pitch * sizeof(float) <= L0SlotBytes);
    TileLeftCompact<float, M, Width, kStepRows, Width> a;
    TileRight<float, Width, Pitch, Width, N> b;
    TASSIGN(a, Bank * L0SlotBytes);
    TASSIGN(b, Bank * L0SlotBytes);
    if constexpr (Offset == 512)
        wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
    TEXTRACT(a, x, 0, Offset);
    TEXTRACT(b, w, Offset, 0);
    if constexpr (Bank == 0) {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID0);
    } else {
        set_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
        wait_flag(PIPE_MTE1, PIPE_M, EVENT_ID1);
    }
    if constexpr (!Offset)
        TMATMUL(out, a, b);
    else
        TMATMUL_ACC(out, out, a, b);
    if constexpr (!Offset)
        set_flag(PIPE_M, PIPE_MTE1, EVENT_ID0);
}

__aicore__ inline void fetch_rows(Args args, int owner) {
    X x;
    TASSIGN(x,0);
    // All 32 owners loaded W while the H0 vectors pulled rank stripes.
    using Shape = TileShape2D<float, kStepRows, K>;
    using Stride = BaseShape2D<float, kStepRows, 4 * kHiddenSize>;
    GlobalTensor<float, Shape, Stride> rows(data_at(args, 0) + owner * K);
    TLOAD(x, rows);
}

// Gate and Shared return the low 40 KiB before their final L1 reads.
// H0 has already released the residual on MTE2. This read is not
// speculative on failure. Idle C30..31 keep their ordinary local fetch.
struct PrimeRows {
    uint64_t boundary;
    int owner;
    __aicore__ inline void operator()() const {
        // A standalone H0 ending at Gate has no projection packet
        // and no subsequent finish() to consume the credit.
        if (!boundary) return;
        static_assert(M*K*sizeof(float)==40960);
        set_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
        wait_flag(PIPE_MTE1,PIPE_MTE2,EVENT_ID5);
        fetch_rows(linear(boundary),owner);
        set_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
    }
};

// Gate has already extracted K0..1023 of its right operand into
// L0B. The MTE1 -> MTE2 credit in preload_gate frees the overlapping
// part of [160,240) KiB. Queue this weight behind the BF16 inputs,
// before the low 40 KiB are returned for the residual. Event 5 from
// PrimeRows then covers both operands, including across generations.
struct GatePrimeRows {
    PrimeRows rows;
    TargetTrace& trace;
    int layer;

    __aicore__ inline void operator()() const {
        if (!rows.boundary) return;
        const auto start = trace.begin();
        preload(linear(rows.boundary), rows.owner);
        trace.end(start, kStageHcProjection, layer, 0x42);
        rows();
    }
};

__aicore__ inline void finish(Args args, int owner) {
    const auto saved = get_ctrl();
    X x;
    W w;
    Result out;
    TASSIGN(x, 0);
    TASSIGN(w, WeightBase);
    TASSIGN(out, 0);
    out.SetMadTF32Mode(RoundMode::CAST_ROUND);
    if (route_c::gate_owner(owner) || route_c::shared_owner(owner)) {
        wait_flag(PIPE_MTE2,PIPE_MTE1,EVENT_ID5);
    } else {
        fetch_rows(args,owner);
        PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
    }
    step<0, 256, 0>(x, w, out);
    step<256, 256, 1>(x, w, out);
    step<512, 128, 0>(x, w, out);
    // X4 and W13 overwrite both inputs. Return L1 as soon as the
    // last K128 extract retires. Shared Down reuses the L0 operands.
    set_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    wait_flag(PIPE_MTE1, PIPE_MTE2, EVENT_ID6);
    set_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    wait_flag(PIPE_M, PIPE_MTE1, EVENT_ID6);
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    using DstShape = TileShape2D<float, kStepRows, N>;
    using DstStride = BaseShape2D<float, kStepRows, Pitch>;
    GlobalTensor<float, DstShape, DstStride> dst(data_at(args, 2) + owner * M * Pitch);
    TSTORE(dst, out);
    // run_route_c posts #11 on this same FIX queue, and only the
    // coefficient consumers wait on its completion. Retain L0C
    // through the FIX read without stalling Plan on the scalar pipe.
    set_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    wait_flag(PIPE_FIX, PIPE_M, EVENT_ID6);
    set_ctrl(saved);
}
} // namespace dsv41_k7::runtime::ffn_projection
#endif
