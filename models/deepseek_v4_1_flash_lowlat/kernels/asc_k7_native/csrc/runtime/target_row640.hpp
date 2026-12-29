// Copyright (c) PyPTO Contributors.
#pragma once

// Included in the private Target one-hop vector namespace.
#include <dsv41_k7/global_contract.hpp>
constexpr int kHcRowColumns = GlobalTopology::hidden_columns_per_rank;
using Work = dsv41::mesh_ub::FusedPanelWork<kHcRowColumns, 1, true, true, 0, 0, true, 8>;
using RowSum = dsv41::mesh_prenorm::resident::RmsRow<float, kHcRowColumns>;
constexpr int kRmsTmp = Work::End;
constexpr int kHcTmp = kRmsTmp + 64;
static_assert(kHcTmp + 64 <= 64 * 1024);
static_assert(Work::RemoteRowBytes == GlobalTopology::step_rows * kHcRowColumns * sizeof(bfloat16_t) &&
              Work::ResRowBytes == 4 * kHcRowColumns * sizeof(float));
static_assert(Work::RemoteOff + Work::RemoteRowBytes == Work::ResidualOff);

// Four certified origins per group. The whole first group enters FP32
// directly. Only finish640 rounds, after the complementary four arrive.
__tf__ __aicore__ void first_four(Work::RemoteRow::TileDType __in__ src,
                                RowSum::TileDType __out__ sum)
{
    auto* wire = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* acc = (__ubuf__ float*)__cce_get_tile_ptr(sum);
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        for (uint16_t col=0;col<kHcRowColumns;col+=64) {
            RegTensor<float> value,next;
            RegTensor<bfloat16_t> bf;
            vlds(bf,wire,col,UNPK_B16);
            vcvt(value,bf,all,PART_EVEN);
#pragma unroll
            for (uint16_t slot=1;slot<4;++slot) {
                vlds(bf,wire,slot*kHcRowColumns+col,UNPK_B16);
                vcvt(next,bf,all,PART_EVEN);
                vadd(value,value,next,all,MODE_ZEROING);
            }
            vsts(value,acc,col,NORM_B32,all);
        }
    }
}

__aicore__ inline void fold_four()
{
    Work::RemoteRow wire(GlobalTopology::step_rows);
    RowSum sum;
    TASSIGN(wire,Work::RemoteOff);
    TASSIGN(sum,Work::Contracted);
    set_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    wait_flag(PIPE_MTE2,PIPE_V,EVENT_ID0);
    first_four(wire.data(),sum.data());
}

// Two local FP32 reductions per stripe. Keep the HC VMULA address
// contract separate from the compact RMS row. Never round a partial.
__tf__ __aicore__ void finish640(Work::RemoteRow::TileDType __in__ src,
    Work::ResRow::TileDType __in__ residual, Work::ResRow::TileDType __out__ result,
    dsv41::comm::PostCoeff::TileDType __in__ post, dsv41::comm::Mix::TileDType __in__ mix,
    dsv41::comm::PostCoeff::TileDType __in__ prior, RowSum::TileDType sum)
{
    auto* wire = (__ubuf__ bfloat16_t*)__cce_get_tile_ptr(src);
    auto* x = (__ubuf__ float*)__cce_get_tile_ptr(residual);
    auto* y = (__ubuf__ float*)__cce_get_tile_ptr(result);
    auto* acc = (__ubuf__ float*)__cce_get_tile_ptr(sum);
    auto* p = (__ubuf__ float*)__cce_get_tile_ptr(post);
    auto* c = (__ubuf__ float*)__cce_get_tile_ptr(mix);
    auto* pre = (__ubuf__ float*)__cce_get_tile_ptr(prior);
    auto* rms = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kRmsTmp));
    auto* hc = reinterpret_cast<__ubuf__ float*>(static_cast<uintptr_t>(kHcTmp));
    __VEC_SCOPE__ {
        const auto all = pset_b32(PAT_ALL);
        const auto one = pset_b32(PAT_VL1);
        RegTensor<float> compact;
        RegTensor<int32_t> lanes;
        vbr(compact,0.0f);
        vci(lanes,0,INC_ORDER);
        mem_bar(VST_VLD);
        for (uint16_t group = 0; group < 2; ++group) {
            RegTensor<float> squares, hc_sum, zero;
            vbr(squares, 0.0f);
            vbr(hc_sum, 0.0f);
            for (uint16_t part = 0; part < 5; ++part) {
                const int col = group * 320 + part * 64;
                RegTensor<float> v, next, x0, x1, x2, x3, coeff, prod, out, left, right;
                RegTensor<bfloat16_t> bf;
                vlds(v, acc, col, NORM);
#pragma unroll
                for (uint16_t slot = 4; slot < 8; ++slot) {
                    vlds(bf, wire, slot * kHcRowColumns + col, UNPK_B16);
                    vcvt(next, bf, all, PART_EVEN);
                    vadd(v, v, next, all, MODE_ZEROING);
                }
                vcvt(bf, v, all, ROUND_R, RS_DISABLE, PART_EVEN);
                vcvt(v, bf, all, PART_EVEN);
                vlds(x0, x, col, NORM);
                vlds(x1, x, kHcRowColumns + col, NORM);
                vlds(x2, x, 2 * kHcRowColumns + col, NORM);
                vlds(x3, x, 3 * kHcRowColumns + col, NORM);
#pragma unroll
                for (uint16_t s = 0; s < 4; ++s) {
                    vlds(coeff, p, s, BRC_B32);
                    vmul(out, v, coeff, all, MODE_ZEROING);
                    vlds(coeff, c, s, BRC_B32);
                    vmul(prod, x0, coeff, all, MODE_ZEROING);
                    vadd(out, out, prod, all, MODE_ZEROING);
                    vlds(coeff, c, 4 + s, BRC_B32);
                    vmul(prod, x1, coeff, all, MODE_ZEROING);
                    vadd(out, out, prod, all, MODE_ZEROING);
                    vlds(coeff, c, 8 + s, BRC_B32);
                    vmul(prod, x2, coeff, all, MODE_ZEROING);
                    vadd(out, out, prod, all, MODE_ZEROING);
                    vlds(coeff, c, 12 + s, BRC_B32);
                    vmul(prod, x3, coeff, all, MODE_ZEROING);
                    vadd(out, out, prod, all, MODE_ZEROING);
                    vsts(out, y, s * kHcRowColumns + col, NORM_B32, all);
                    vmula(hc_sum, out, out, all, MODE_ZEROING);
                    vlds(coeff, pre, s, BRC_B32);
                    vmul(prod, out, coeff, all, MODE_ZEROING);
                    if (s == 0) left = prod;
                    else if (s == 1) vadd(left, left, prod, all, MODE_ZEROING);
                    else if (s == 2) right = prod;
                    else vadd(right, right, prod, all, MODE_ZEROING);
                }
                vadd(left, left, right, all, MODE_ZEROING);
                vsts(left, acc, col, NORM_B32, all);
                vmul(left, left, left, all, MODE_ZEROING);
                vadd(squares, squares, left, all, MODE_ZEROING);
            }
            vbr(zero, 0.0f);
            vcadd(squares, squares, all, MODE_ZEROING);
            MaskReg slot;
            vcmps_eq(slot,lanes,static_cast<int32_t>(4*group),all);
            vdup(compact,squares,slot,POS_LOWEST,MODE_MERGING);
            vcadd(hc_sum, hc_sum, all, MODE_ZEROING);
            vsel(hc_sum, hc_sum, zero, one);
            vsts(hc_sum, hc + group * 8, 0, NORM_B32, pset_b32(PAT_VL8));
        }
        static_assert(kRmsTmp%32==0);
        vsts(compact,rms,0,NORM_B32,pset_b32(PAT_VL8));
    }
}

__aicore__ __attribute__((noinline)) void post_row(bool ffn,bool retained)
{
    dsv41::comm::PostCoeff p, pre;
    dsv41::comm::Mix mix;
    Work::ResRow x, y;
    Work::RemoteRow wire(GlobalTopology::step_rows);
    RowSum sum;
    TASSIGN(p,retained ? h1_feed::Post : Work::PostOff);
    TASSIGN(pre,retained ? h1_feed::Pre : Work::PreOff);
    TASSIGN(mix,retained ? h1_feed::Mix : Work::MixOff);
    TASSIGN(x,retained ? h1_feed::Residual : Work::ResidualOff);
    TASSIGN(y,ffn ? Work::Result : h1_feed::Residual);
    TASSIGN(wire, Work::RemoteOff);
    TASSIGN(sum, Work::Contracted);
    finish640(wire.data(), x.data(), y.data(), p.data(), mix.data(), pre.data(), sum.data());
}

// FFN still consumes the GM copy. H1 reads the original FP32 result
// directly from its own high UB address.
__aicore__ inline void store_output(const Work& work,bool ffn) {
    Work::ResAll y(4);
    TASSIGN(y,ffn ? Work::Result : h1_feed::Residual);
    Work::ResAllGM dst(work.panel.output+work.first*4*kHiddenSize+work.column,
                       {4,kColumns},{4,kHiddenSize});
    pto::TSTORE(dst,y);
}

// The private normalized-row buffer is independent of next_squares.
// Eight owners x eight FP32 words occupy one contiguous 256-byte row.
__aicore__ inline void store_dense_rms(const Work& work) {
    pto_copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint8_t*>(work.panel.rms.squares+work.first*64+work.worker*8),
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(kRmsTmp)),0,1,32,0,0,0);
}

__aicore__ inline void store_row_stats(const Work& work, __gm__ float* dst, int src)
{
    pto_copy_ubuf_to_gm_align_v2(
        reinterpret_cast<__gm__ uint8_t*>(dst + work.first * kOneHopSquareRowWords + work.worker * 64),
        reinterpret_cast<__ubuf__ uint8_t*>(static_cast<uintptr_t>(src)), 0, 2, 16, 0, 128, 32);
}
