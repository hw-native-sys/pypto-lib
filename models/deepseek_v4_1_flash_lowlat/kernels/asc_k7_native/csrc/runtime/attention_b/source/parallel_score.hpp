#pragma once
__aicore__ inline bool indexed_full(const __gm__ resident::TargetLayer &layer) {
    if (!layer.source)
        return false;
    const auto &a = *aux::pointer<const aux::SourceArgs>(layer.source);
    return scan::long_scan_eligible(a) && ::dsv41::load_device_i32(aux::pointer<int32_t>(a.request) + 1) == kStepRows &&
           ::dsv41::load_device_i32(aux::pointer<int32_t>(a.request)) >= SourceContract::Geometry::archive_seed;
}

#ifdef __DAV_CUBE__
namespace linear {
using namespace ::dsv41;
using Plan = source_v2::Front;
constexpr int Input = compression::Input, Query = 0, Index = Plan::qb;
constexpr int A = 186368, Last = 98304;
static_assert(Plan::qb + Index == Input && Input == 337920);
static_assert(A + Plan::qa == SourceContract::l1_bytes);
static_assert(Input <= A + 5 * 32768 && Last >= 16 * 5120 + 2560);
static_assert(Index >= 16 * 5120 + 2560 && 2 * 5120 * 16 <= Plan::qb);
struct Bank {
    __gm__ F *ptr;
    int b;
    __aicore__ inline Bank(const __gm__ resident::TargetLayer &layer, int block)
        : ptr(aux::pointer<F>(aux::pointer<int64_t>(layer.source_query)[Plan::pointer_word])), b(block) {}
    __aicore__ inline __gm__ F *a() const { return ptr + b * Plan::qa; }
    __aicore__ inline __gm__ F *index() const { return ptr + Plan::index + b * Plan::qb; }
    __aicore__ inline __gm__ F *main() const { return ptr + Plan::main + b * Plan::qb; }
};

__aicore__ inline void prime(const __gm__ resident::TargetLayer &layer, int b) {
    const Bank w(layer, b);
    if (b < 28) {
        reuse::raw_panel<Plan::qa>(w.a(), A);
        reuse::raw_panel<Plan::qb - Last>(w.main() + Last, Last);
    } else {
        const auto &src = *aux::pointer<const aux::SourceArgs>(layer.source);
        reuse::raw_panel<Plan::qb>(w.index(), Index);
        if (compression::score_owner(src.reindex, b))
            compression::right<16>(compression::score(layer.source_score, b));
        else
            reuse::raw_panel<Plan::qb>(w.main(), Query);
    }
}
} // namespace linear
#endif
