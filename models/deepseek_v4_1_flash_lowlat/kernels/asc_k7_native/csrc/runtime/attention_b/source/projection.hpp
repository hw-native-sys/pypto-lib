// One NZ carrier for the full K=5120. Index-score factors and compressor
// projections reuse the X slot at different points in the query lifetime.
#pragma once
#ifdef __DAV_CUBE__
namespace compression {
using namespace ::dsv41;
constexpr int K = SourceContract::Geometry::hidden;
constexpr int AccBase = SourceContract::UB::compression_acc_base;
constexpr int Input = 2 * source_v2::Front::qb;
constexpr int Weight = 0;
static_assert(K == 5120 && Input + M * K * 2 <= SourceContract::l1_bytes);
static_assert(32 * K * 2 <= Input && AccBase >= 2 * 8192);

struct Panel {
    __gm__ bfloat16_t *x, *w;
    __gm__ float *y;
    int stride;
};

__aicore__ inline bool score_owner(bool reindex, int b) {
    return reindex ? b == 28 || b == 29 : b >= 30;
}
__aicore__ inline Panel score(uint64_t packet, int b) {
    auto *p = aux::pointer<int64_t>(packet);
    const int col = (b & 1) * 16;
    return {::dsv41::data<bfloat16_t>(p, 0), ::dsv41::data<bfloat16_t>(p, 1) + K * col,
            ::dsv41::data<float>(p, 2) + col, 32};
}
__aicore__ inline Panel latent(const __gm__ aux::SourceArgs &a, int b) {
    const bool pair = a.ratio == 2;
    auto *p = aux::pointer<int64_t>(pair ? a.pair : a.latent_projection);
    const int col = pair ? (b & 15) * 32 : b * 16;
    const int side = pair && b >= 16;
    return {::dsv41::data<bfloat16_t>(p, 0), ::dsv41::data<bfloat16_t>(p, 1 + side) + K * col,
            ::dsv41::data<float>(p, pair ? 3 + side : 2) + col, 512};
}
__aicore__ inline void activation(const Panel &p) {
    Tile<TileType::Mat, bfloat16_t, M, K, BLayout::ColMajor, kStepRows, K, SLayout::RowMajor> dst;
    TASSIGN(dst, Input);
    reuse::ND<bfloat16_t, kStepRows, K> src(p.x);
    TLOAD(dst, src);
}
template <int N> __aicore__ inline void right(const Panel &p) {
    MatNZ<bfloat16_t, K, N> dst;
    TASSIGN(dst, Weight);
    ::dsv41::GM<bfloat16_t, K, N, Layout::NZ> src(p.w, {K, N}, {K, p.stride});
    TLOAD<TLoadL2Hint::NotAllocKeep>(dst, src);
}
template <int N> __aicore__ __attribute__((noinline)) inline void contract(Panel p) {
    constexpr int Step = N == 32 ? 512 : 1024;
    constexpr int Count = K / Step;
    static_assert(Step * N * 2 == 32768 && M * Step * 2 <= 32768);
    MatNZ<bfloat16_t, M, K> x;
    MatNZ<bfloat16_t, K, N> w;
    Acc<N> sum;
    TASSIGN(x, Input);
    TASSIGN(w, Weight);
    TASSIGN(sum, AccBase);
    PtoSetWaitFlag<PIPE_MTE2, PIPE_MTE1>();
#pragma clang loop unroll(disable)
    for (int i = 0; i < Count; ++i) {
        const int bank = i & 1;
        const auto ev = static_cast<event_t>(bank);
        TileLeft<bfloat16_t, M, Step> a;
        TileRight<bfloat16_t, Step, N> b;
        TASSIGN(a, bank * 32768);
        TASSIGN(b, bank * 32768);
        if (i >= 2)
            wait_flag(PIPE_M, PIPE_MTE1, ev);
        TEXTRACT(a, x, 0, i * Step);
        TEXTRACT(b, w, i * Step, 0);
        set_flag(PIPE_MTE1, PIPE_M, ev);
        wait_flag(PIPE_MTE1, PIPE_M, ev);
        if (!i)
            TMATMUL(sum, a, b);
        else
            TMATMUL_ACC(sum, sum, a, b);
        if (i + 2 < Count)
            set_flag(PIPE_M, PIPE_MTE1, ev);
    }
    PtoSetWaitFlag<PIPE_MTE1, PIPE_MTE2>();
    PtoSetWaitFlag<PIPE_M, PIPE_MTE1>();
    PtoSetWaitFlag<PIPE_M, PIPE_FIX>();
    using Live = Tile<TileType::Acc, float, M, N, BLayout::ColMajor, kStepRows, N, SLayout::RowMajor, 1024>;
    Live result;
    TASSIGN(result, AccBase);
    ::dsv41::GM<float, kStepRows, N> dst(p.y, {kStepRows, N}, {kStepRows, p.stride});
    TSTORE(dst, result);
    PtoSetWaitFlag<PIPE_FIX, PIPE_M>();
}
} // namespace compression
#endif
