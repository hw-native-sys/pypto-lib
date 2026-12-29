#pragma once
// A single native RHS per QA/KV producer and two per dual query.
namespace dsv41_k7::runtime::source_v2 {
struct Rotation {
    static constexpr int First = 8 * 32 * 128 * 68;
    static constexpr int Extra = 8 * (2 * 2048 * 32 + 2 * 2048 * 4);
    static constexpr int Prefix = 48, Leaves = 48, Stride = 112;
    static constexpr int Summary = 8 * 320;
    static constexpr int Live = Summary + Stride * Leaves;
    static_assert(Live + 8 * 8 <= 8 * 1024);
};
struct Front {
    static constexpr int qa = 64 * 5120 * 33 / 32;
    static constexpr int qb = 128 * 1280 * 33 / 32;
    static constexpr int main = 28 * qa;
    static constexpr int index = main + 32 * qb;
    static constexpr int bytes = index + 32 * qb;
    static constexpr int pointer_word = 13;
};
static_assert(Front::qa == 337920 && Front::qb == 168960 && Front::bytes == 20275200);
} // namespace dsv41_k7::runtime::source_v2
