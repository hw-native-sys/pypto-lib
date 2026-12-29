#pragma once
#include <dsv41_k7/engram_if.hpp>
#include "resident_native_engram_lookup.hpp"

namespace dsv41_k7::engram {

#ifdef __DAV_VEC__
// Fused 4-panel (256-col) row restore + MXFP8 quantization directly into
// PayloadUb (4 * M * KTile) and CodesUb (4 * M * Groups):
// - Eliminates the 8 KiB ExpandedUb intermediate roundtrip and TEXPANDS(8 KiB).
// - Quantizes ONLY live rows (0..rows-1); padded rows are pre-filled concurrently
//   with hashes/bases load. Preserves exact BF16 rounding (0 ULP bit-exact!).
__tf__ __aicore__ inline void restore_and_quantize_feature_row(
    pto::Tile<pto::TileType::Vec, dsv41::F, 1, kFeatureWidth>::TileDType __in__ raw_arg,
    pto::Tile<pto::TileType::Vec, dsv41::F, 4 * dsv41::M, dsv41::KTile>::TileDType __out__ payload_arg,
    pto::Tile<pto::TileType::Vec, uint8_t, 1, 4 * dsv41::M * dsv41::Groups>::TileDType __out__ codes_arg,
    uint16_t row,
    bool valid,
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7)
{
    auto *src = (__ubuf__ uint8_t *)__cce_get_tile_ptr(raw_arg);
    auto *payload = (__ubuf__ uint8_t *)__cce_get_tile_ptr(payload_arg);
    auto *codes = (__ubuf__ uint16_t *)__cce_get_tile_ptr(codes_arg);
    __VEC_SCOPE__ {
        const auto full = pset_b32(PAT_ALL);
        const auto lower = pset_b32(PAT_VL32);
        MaskReg upper;
        pnot(upper, lower, full);
        const auto one = pset_b16(PAT_VL1);
        const auto bytes = pset_b8(PAT_ALL);
        RegTensor<int32_t> scale_one, max_recip_exponent;
        vdup(scale_one, dsv41::ScaleOne, full, MODE_ZEROING);
        vdup(max_recip_exponent, 254, full, MODE_ZEROING);
        const int p_off = row * dsv41::KTile;
        if (valid) {
            vector_f8e4m3 raw;
            RegTensor<float> val, sa, sb;
            RegTensor<bfloat16_t> res;
            // Panel 0
            vlds((RegTensor<uint8_t> &)raw, src, 0, UNPK4_B8);
            vcvt(val, raw, bytes, PART_P0);
            vbr(sa, s0);
            vbr(sb, s1);
            vsel(sa, sa, sb, lower);
            vmul(val, val, sa, full, MODE_ZEROING);
            vcvt(res, val, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(val, res, full, PART_EVEN);
            dsv41::encode_activation_group(val, payload + 0 * dsv41::M * dsv41::KTile, codes + 0 * dsv41::M,
                                           p_off, row, dsv41::KTile, false,
                                           full, lower, upper, one, scale_one, max_recip_exponent);
            // Panel 1
            vlds((RegTensor<uint8_t> &)raw, src, 64, UNPK4_B8);
            vcvt(val, raw, bytes, PART_P0);
            vbr(sa, s2);
            vbr(sb, s3);
            vsel(sa, sa, sb, lower);
            vmul(val, val, sa, full, MODE_ZEROING);
            vcvt(res, val, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(val, res, full, PART_EVEN);
            dsv41::encode_activation_group(val, payload + 1 * dsv41::M * dsv41::KTile, codes + 1 * dsv41::M,
                                           p_off, row, dsv41::KTile, false,
                                           full, lower, upper, one, scale_one, max_recip_exponent);
            // Panel 2
            vlds((RegTensor<uint8_t> &)raw, src, 128, UNPK4_B8);
            vcvt(val, raw, bytes, PART_P0);
            vbr(sa, s4);
            vbr(sb, s5);
            vsel(sa, sa, sb, lower);
            vmul(val, val, sa, full, MODE_ZEROING);
            vcvt(res, val, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(val, res, full, PART_EVEN);
            dsv41::encode_activation_group(val, payload + 2 * dsv41::M * dsv41::KTile, codes + 2 * dsv41::M,
                                           p_off, row, dsv41::KTile, false,
                                           full, lower, upper, one, scale_one, max_recip_exponent);
            // Panel 3
            vlds((RegTensor<uint8_t> &)raw, src, 192, UNPK4_B8);
            vcvt(val, raw, bytes, PART_P0);
            vbr(sa, s6);
            vbr(sb, s7);
            vsel(sa, sa, sb, lower);
            vmul(val, val, sa, full, MODE_ZEROING);
            vcvt(res, val, full, ROUND_R, RS_DISABLE, PART_EVEN);
            vcvt(val, res, full, PART_EVEN);
            dsv41::encode_activation_group(val, payload + 3 * dsv41::M * dsv41::KTile, codes + 3 * dsv41::M,
                                           p_off, row, dsv41::KTile, false,
                                           full, lower, upper, one, scale_one, max_recip_exponent);
        } else {
            RegTensor<float> zero;
            vdup(zero, 0.0f, full, MODE_ZEROING);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                dsv41::encode_activation_group(zero, payload + p * dsv41::M * dsv41::KTile, codes + p * dsv41::M,
                                               p_off, row, dsv41::KTile, false,
                                               full, lower, upper, one, scale_one, max_recip_exponent);
            }
        }
    }
}

// Pipelined single-RTT per-feature Engram lookup worker:
// - Splits remote HCCS fetches into two halves (rows 0..half-1 and half..rows-1)
//   so fused restore+quantize of the first half overlaps remote HCCS RTT of the
//   second half with zero extra HCCS traffic.
// - Eliminates ExpandedUb (8 KiB) and padded-row (8..15) quantization work.
__aicore__ inline void lookup_feature_worker(const __gm__ LookupArgs &args, int cluster, int role, int feature)
{
    using namespace pto;
    using namespace dsv41;
    using resident::engram_lookup::decode_scale;
    const int lane = 2 * cluster + role - 1;
    auto *active = reinterpret_cast<__gm__ uint32_t *>(args.active_rows);
    const uint32_t rows = static_cast<uint32_t>(__builtin_cce_ld_dev(active, 0));
    auto *faults = reinterpret_cast<__gm__ uint32_t *>(args.faults) + 16 * lane;
    if (rows == 0 || rows > kStepRows || args.bank >= kBanks || args.reserved != 0) {
        __builtin_cce_st_dev(1u, faults, 0);
        return;
    }

    constexpr int PanelsPerFeature = kFeatureWidth / KTile;  // 4
    static_assert(PanelsPerFeature == 4);
    constexpr int HashesUb = 0;                               // 768 B (aligned 1024)
    constexpr int BasesUb = 1024;                             // 64 B (aligned 1024 -> 2048)
    constexpr int RawUb = 2048;                               // 8 * 256 = 2048 B -> 4096
    constexpr int ScalePagesUb = 4096;                        // 8 * 32 = 256 B -> 4352 (align 5120)
    constexpr int PayloadUb = 5120;                           // 4 * 16 * 64 = 4096 B -> 9216
    constexpr int CodesUb = 9216;                             // 4 * 32 = 128 B -> 9344

    using HashTile = Tile<TileType::Vec, int32_t, 1, kStepRows * kFeatures>;
    using BaseTile = Tile<TileType::Vec, uint64_t, 1, kTpWorldSize>;
    using RawRow256 = Tile<TileType::Vec, F, 1, kFeatureWidth>;
    using Page = Tile<TileType::Vec, uint8_t, 1, 32>;
    using PayloadAll = Tile<TileType::Vec, F, PanelsPerFeature * M, KTile>;
    using CodesAll = Tile<TileType::Vec, uint8_t, 1, PanelsPerFeature * M * Groups>;

    HashTile hash_ub;
    BaseTile base_ub;
    TASSIGN(hash_ub, HashesUb);
    TASSIGN(base_ub, BasesUb);
    ::dsv41::GM<int32_t, 1, kStepRows * kFeatures> hash_gm(reinterpret_cast<__gm__ int32_t *>(args.hashes));
    ::dsv41::GM<uint64_t, 1, kTpWorldSize> base_gm(reinterpret_cast<__gm__ uint64_t *>(args.shard_bases));
    TLOAD(hash_ub, hash_gm);
    TLOAD(base_ub, base_gm);
    set_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    // Pre-fill padded-row defaults (payload=0, scale=ScaleOne) on PIPE_V
    // concurrently with hashes/bases TLOAD.
    PayloadAll payload_all;
    Tile<TileType::Vec, uint8_t, PanelsPerFeature * M, KTile> payload_bytes;
    CodesAll codes_all;
    TASSIGN(payload_all, PayloadUb);
    TASSIGN(payload_bytes, PayloadUb);
    TASSIGN(codes_all, CodesUb);
    TEXPANDS(payload_bytes, static_cast<uint8_t>(0));
    TEXPANDS(codes_all, static_cast<uint8_t>(ScaleOne));

    wait_flag(PIPE_MTE2, PIPE_S, EVENT_ID0);

    const uint32_t half = rows > 1 ? (rows >> 1) : rows;
    int scale_lanes[kStepRows];
    uint32_t errors = 0;
    auto issue_range = [&](uint32_t lo, uint32_t hi, event_t ev) __aicore__ {
        for (uint32_t row = lo; row < hi; ++row) {
            const int32_t id = hash_ub.GetValue(row * kFeatures + feature);
            const auto location = locate(args.bank, id);
            scale_lanes[row] = -1;
            if (location.owner < 0) {
                errors |= 1u << (1 + row);
                continue;
            }
            const uint64_t base = base_ub.GetValue(location.owner);
            if (base == 0) {
                errors |= 1u << (1 + row);
                continue;
            }
            scale_lanes[row] = location.scale_lane;
            RawRow256 data_row;
            Page scale_page;
            TASSIGN(data_row, RawUb + row * kFeatureWidth);
            TASSIGN(scale_page, ScalePagesUb + row * 32);
            ::dsv41::GM<F, 1, kFeatureWidth> source(reinterpret_cast<__gm__ F *>(base + location.payload));
            ::dsv41::GM<uint8_t, 1, 32> scales(reinterpret_cast<__gm__ uint8_t *>(base + location.scale_page));
            TLOAD<TLoadL2Hint::NotAllocKeep>(data_row, source);
            TLOAD<TLoadL2Hint::NotAllocKeep>(scale_page, scales);
        }
        set_flag(PIPE_MTE2, PIPE_S, ev);
        set_flag(PIPE_MTE2, PIPE_V, ev);
    };

    auto process_range = [&](uint32_t lo, uint32_t hi, event_t ev) __aicore__ {
        wait_flag(PIPE_MTE2, PIPE_S, ev);
        wait_flag(PIPE_MTE2, PIPE_V, ev);
        for (uint32_t row = lo; row < hi; ++row) {
            const int sl = scale_lanes[row];
            RawRow256 raw;
            Page scale_page;
            TASSIGN(raw, RawUb + row * kFeatureWidth);
            TASSIGN(scale_page, ScalePagesUb + row * 32);
            if (sl >= 0) {
                restore_and_quantize_feature_row(
                    raw.data(), payload_all.data(), codes_all.data(), static_cast<uint16_t>(row), true,
                    decode_scale(scale_page.GetValue(sl + 0)), decode_scale(scale_page.GetValue(sl + 1)),
                    decode_scale(scale_page.GetValue(sl + 2)), decode_scale(scale_page.GetValue(sl + 3)),
                    decode_scale(scale_page.GetValue(sl + 4)), decode_scale(scale_page.GetValue(sl + 5)),
                    decode_scale(scale_page.GetValue(sl + 6)), decode_scale(scale_page.GetValue(sl + 7)));
            } else {
                restore_and_quantize_feature_row(
                    raw.data(), payload_all.data(), codes_all.data(), static_cast<uint16_t>(row), false,
                    0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
    };

    // Issue both halves back-to-back on MTE2, then consume half 0 while half 1
    // finishes arriving over HCCS.
    issue_range(0, half, EVENT_ID1);
    if (half < rows) issue_range(half, rows, EVENT_ID2);
    process_range(0, half, EVENT_ID1);
    if (half < rows) process_range(half, rows, EVENT_ID2);

    set_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);
    wait_flag(PIPE_V, PIPE_MTE3, EVENT_ID0);

    auto *payload = reinterpret_cast<__gm__ F *>(args.payload);
    auto *codes = reinterpret_cast<__gm__ uint8_t *>(args.scales);
    const int base_panel = feature * PanelsPerFeature;
    #pragma unroll
    for (int p = 0; p < PanelsPerFeature; ++p) {
        Vec64<F> output;
        TASSIGN(output, PayloadUb + p * M * KTile);
        ::dsv41::GM<F, M, KTile> dst(payload + (base_panel + p) * KTile, {M, KTile}, {M, kWidth});
        TSTORE(dst, output);
    }
    ::dsv41::GM<uint8_t, 1, PanelsPerFeature * M * Groups> scale_dst(codes + base_panel * M * Groups);
    TSTORE(scale_dst, codes_all);
    PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
    if (errors) __builtin_cce_st_dev(errors, faults, 0);
}
#endif

}  // namespace dsv41_k7::engram
