#pragma once

#include <cstddef>
#include <cstdint>

#include <dsv41_k7/config.hpp>

// This header is deliberately free of CCE and PTO includes.  It is the
// compile-time source of truth for the local Reuse/Source MLA geometry.  The
// device headers include it before introducing their pipe-specific aliases,
// which keeps the contract usable by host-side packet builders as well.
namespace dsv41_k7 {

struct MlaLease {
    int begin;
    int end;

    constexpr int bytes() const { return end - begin; }
    constexpr bool valid() const { return begin >= 0 && end >= begin; }
    constexpr bool disjoint(const MlaLease& other) const {
        return end <= other.begin || other.end <= begin;
    }
    constexpr bool aliases(const MlaLease& other) const {
        return !disjoint(other);
    }
};

enum class MlaReduction : uint8_t {
    FixedWire,
    MlaOnlineAnyOrder,
    RmsTree,
};

// Global values are the smallest cross-stage contract.  Local buffer and
// event details live in the two contracts below so Source and Reuse can be
// rewritten independently without importing each other's implementation.
struct MlaGlobalContract {
    static constexpr int layers = 30;
    static constexpr int world = kTpWorldSize;
    static constexpr int clusters = kNumClusters;
    static constexpr int cube_workers = kNumClusters;
    static constexpr int vector_workers = kNumClusters * kAivPerCluster;
    static constexpr int tokens = kStepRows;
    static constexpr int heads = 16;
    static constexpr int mla_splits = 21;
    static constexpr int event_generation_bits = 16;
    static constexpr int ring_slots = 80;
    static constexpr MlaReduction mla_reduction = MlaReduction::MlaOnlineAnyOrder;
    static constexpr MlaReduction rms_reduction = MlaReduction::RmsTree;
    static constexpr bool fixed_wire_order = false;
};

struct ReuseMlaContract {
    static constexpr int layers = kTargetLayers - 2 * 1 - 8;
    static constexpr int l1_bytes = kAicL1Bytes;
    static constexpr int ub_bytes = kAivUbUsableBytes;
    static constexpr int l0_bank_bytes = 32 * 1024;
    static constexpr int l0_left_bank_bytes = l0_bank_bytes / 2;
    static constexpr int qa_panel_bytes = 5120 * 64;

    struct Ownership {
        static constexpr int workers_per_cluster = 3;
        static constexpr int cube_workers = MlaGlobalContract::cube_workers;
        static constexpr int vector_workers = MlaGlobalContract::vector_workers;
        static constexpr int qnorm_owners = 8;
        static constexpr int hc_owners = 4;
        static constexpr int oa_owners = 16;
        static constexpr int ob_owners = MlaGlobalContract::clusters;
    };

    struct Geometry {
        static constexpr int hidden = kHiddenSize;
        static constexpr int cube_workers = MlaGlobalContract::cube_workers;
        static constexpr int vector_workers = MlaGlobalContract::vector_workers;
        static constexpr int tokens = MlaGlobalContract::tokens;
        static constexpr int heads = MlaGlobalContract::heads;
        static constexpr int local_heads = 8;
        static constexpr int head_dim = 512;
        static constexpr int query_width = 1280;
        static constexpr int compressed_parts = 16;
        static constexpr int window_parts = 5;
        static constexpr int mla_splits = compressed_parts + window_parts;
        static constexpr int kv_tile_k = 64;
        static constexpr int kv_tile_keys = 128;
        static constexpr int key_half = 64;
        static constexpr int window_keys = 32;
        static constexpr int ob_width = 160;
        static constexpr int oa_width = 64;
        static constexpr int split_record_words = 16;
        static constexpr int split_stride = head_dim * sizeof(uint16_t) * 4;
        static constexpr int qk_width = 128;
        static constexpr int qk_chunks = head_dim / qk_width;
        static constexpr int hc_k = 640;
        static constexpr int hc_owners = 4;
        static constexpr int oa_owners = 16;
    };

    // L1 leases are byte ranges.  Reuse deliberately has temporal aliases
    // between the attention and output phases.  Ranges within a phase are
    // disjoint, while every cross-phase alias is named and asserted below.
    struct L1 {
        static constexpr MlaLease woa{0, 4096 * 64};
        static constexpr MlaLease swa{woa.end, woa.end + 128 * 64};
        static constexpr MlaLease wob_hi{0, 1024 * Geometry::ob_width};
        static constexpr MlaLease swb_hi{wob_hi.end, wob_hi.end + 32 * Geometry::ob_width};
        static constexpr MlaLease gather_q_wide{swa.end, swa.end + 16 * 384 * 2};
        static constexpr MlaLease gather_q_tail{gather_q_wide.end, gather_q_wide.end + 16 * 128 * 2};
        static constexpr MlaLease gather_p{gather_q_tail.end, gather_q_tail.end + 32 * 128 * 2};
        static constexpr MlaLease gather_kv_lo{gather_p.end, gather_p.end + 64 * 512 * 2};
        static constexpr MlaLease gather_kv_hi{gather_kv_lo.end, gather_kv_lo.end + 64 * 512 * 2};
        static constexpr MlaLease wob_lo{gather_q_wide.begin, gather_q_wide.begin + 1024 * Geometry::ob_width};
        static constexpr MlaLease swb_lo{wob_lo.end, wob_lo.end + 32 * Geometry::ob_width};
        static constexpr MlaLease activation{swb_lo.end, swb_lo.end + 16 * 4096};
        static constexpr MlaLease activation_scales{activation.end, activation.end + 2048};
        static constexpr MlaLease window_p{l1_bytes - 32 * Geometry::head_dim * 2 -
                                               2 * Geometry::heads * Geometry::window_keys * 2,
                                           l1_bytes - 32 * Geometry::head_dim * 2};
        static constexpr MlaLease window_kv{l1_bytes - 32 * Geometry::head_dim * 2, l1_bytes};

        static constexpr int woa_base = woa.begin;
        static constexpr int swa_base = swa.begin;
        static constexpr int wob_base_hi = wob_hi.begin;
        static constexpr int swb_base_hi = swb_hi.begin;
        static constexpr int gather_q_wide_base = gather_q_wide.begin;
        static constexpr int gather_q_tail_base = gather_q_tail.begin;
        static constexpr int gather_p_base = gather_p.begin;
        static constexpr int gather_kv_lo_base = gather_kv_lo.begin;
        static constexpr int gather_kv_hi_base = gather_kv_hi.begin;
        static constexpr int wob_base_lo = wob_lo.begin;
        static constexpr int swb_base_lo = swb_lo.begin;
        static constexpr int activation_base = activation.begin;
        static constexpr int activation_scales_base = activation_scales.begin;
        static constexpr int qb_scale_base = gather_kv_hi.end;
        static constexpr int window_p_base = window_p.begin;
        static constexpr int window_kv_base = window_kv.begin;
    };

    struct L0 {
        static constexpr int query_base = 16 * 1024;
        static constexpr int qk_acc_base = 196608;
        static constexpr int right_bank_bytes = 64 * 1024 / 2;
        static constexpr int score_bytes = Geometry::heads * 128 * sizeof(float);
        static constexpr int window_score_ub = 65536;
        static constexpr int score_ub = 131072;
    };

    struct UB {
        static constexpr MlaLease prob = {32768, 32768 + 33 * Geometry::window_keys * 2};
        static constexpr MlaLease window_prob = {49152, 49152 + 33 * Geometry::window_keys * 2};
        static constexpr MlaLease score = {L0::score_ub, L0::score_ub + Geometry::heads * Geometry::key_half * sizeof(float)};
        static constexpr MlaLease p_staging = {147456, 147456 + (Geometry::heads + 1) * Geometry::key_half * 2};
        static constexpr MlaLease max_state = {155904, 157696};
        static constexpr int raw_stride = 17408;
        static constexpr int raw_slots = 3;
        static constexpr MlaLease raw = {max_state.end, max_state.end + raw_slots * raw_stride};
        static constexpr int nz_stride = 17408;
        static constexpr int nz_slots = 2;
        static constexpr MlaLease nz = {raw.end, raw.end + nz_slots * nz_stride};
        static constexpr int gather_id_stride = Geometry::window_keys * sizeof(int32_t);
        static constexpr int gather_id_slots = 3;
        static constexpr MlaLease gather_ids = {nz.end, nz.end + gather_id_slots * gather_id_stride};
        static constexpr MlaLease softmax_ids = {gather_ids.end, gather_ids.end + 128 * sizeof(int32_t)};
        static constexpr int used = 240 * 1024;

        static constexpr int score_base = score.begin;
        static constexpr int p_staging_base = p_staging.begin;
        static constexpr int max_state_base = max_state.begin;
        static constexpr int raw_base = raw.begin;
        static constexpr int nz_base = nz.begin;
        static constexpr int gather_id_base = gather_ids.begin;
        static constexpr int softmax_id_base = softmax_ids.begin;
        static constexpr int prob_base = prob.begin;
        static constexpr int window_prob_base = window_prob.begin;
    };

    struct LocalEvent {
        static constexpr int raw_local = 0;
        static constexpr int window_inserted = 1;
        static constexpr int norm_ready = 2;
        static constexpr int query_ready = 3;
        static constexpr int hc_released = 4;
        static constexpr int p_ready = 12;
        static constexpr int score_ready = 13;
        static constexpr int parts_ready = 11;
        static constexpr int merge_ready = 14;
        static constexpr int latent_ready = 15;
        static constexpr int aiv_bank = 16;
        static constexpr int ev_l0b_base = 4;
        static constexpr int ev_raw0 = 2;
        static constexpr int ev_nz0 = 5;
        static constexpr int ev_nz1 = 6;
        static constexpr int trace = 7;
    };

    struct Ffts {
        static constexpr int merge_low = 0;
        static constexpr int all_norm = 1;
        static constexpr int direct_queries = 2;
        static constexpr int all_raw = 3;
        static constexpr int all_queries = 4;
        static constexpr int merge_high = 5;
        static constexpr int latent_high = 6;
        static constexpr int all_parts = 7;
        static constexpr int compressed_ready = 8;
        static constexpr int joint_stats = 9;
        static constexpr int latent_low = 10;
        static constexpr int window_rows = 11;
        static constexpr unsigned cube_mask = (1u << merge_low) | (1u << all_norm) |
            (1u << direct_queries) | (1u << all_raw) | (1u << all_queries) |
            (1u << merge_high) | (1u << latent_high) | (1u << all_parts) |
            (1u << latent_low);
        static constexpr unsigned vector_mask = (1u << compressed_ready) |
            (1u << joint_stats) | (1u << window_rows);
    };

    struct Receipt {
        int producers;
        int consumers;
        bool cross_stage;
    };

    // Counts are part of the audit.  They are intentionally data-only and
    // cannot add a branch or a counter to the hot path.
    static constexpr Receipt all_norm_receipt{8, 24, false};
    static constexpr Receipt all_raw_receipt{32, 32, false};
    static constexpr Receipt all_queries_receipt{32, 32, false};
    static constexpr Receipt all_parts_receipt{32, 32, false};
    static constexpr Receipt merge_receipt{16, 32, false};
    static constexpr Receipt latent_receipt{16, 32, false};

    static_assert(layers == 30);
    static_assert(Geometry::compressed_parts + Geometry::window_parts == MlaGlobalContract::mla_splits);
    static_assert(Geometry::tokens * Geometry::heads * Geometry::mla_splits == 2688);
    static_assert(Geometry::cube_workers + Geometry::vector_workers == 96);
    static_assert(L1::woa.valid() && L1::swa.valid() && L1::gather_q_wide.valid());
    static_assert(L1::woa.disjoint(L1::swa));
    static_assert(L1::swa.disjoint(L1::gather_q_wide));
    static_assert(L1::gather_q_wide.disjoint(L1::gather_q_tail));
    static_assert(L1::gather_q_tail.disjoint(L1::gather_p));
    static_assert(L1::gather_p.disjoint(L1::gather_kv_lo));
    static_assert(L1::gather_kv_lo.disjoint(L1::gather_kv_hi));
    static_assert(L1::activation.disjoint(L1::activation_scales));
    static_assert(L1::window_p.disjoint(L1::window_kv));
    static_assert(L1::gather_kv_hi.end <= L1::window_p.begin);
    static_assert(L1::activation_scales.end <= l1_bytes);
    // Named temporal aliases.  These are intentional and are never live in
    // the same phase: WOB-hi aliases WOA, and WOB-lo aliases Q/KV gather.
    static_assert(L1::wob_hi.aliases(L1::woa));
    static_assert(L1::wob_lo.aliases(L1::gather_q_wide));
    static_assert(L1::wob_lo.aliases(L1::gather_kv_hi));
    static_assert(L1::window_kv.end == l1_bytes);
    static_assert(UB::score.end <= UB::p_staging.begin);
    static_assert(UB::p_staging.end <= UB::max_state.begin);
    static_assert(UB::max_state.end == UB::raw.begin);
    static_assert(UB::raw.end == UB::nz.begin);
    static_assert(UB::nz.end == UB::gather_ids.begin);
    static_assert(UB::gather_ids.end == UB::softmax_ids.begin);
    static_assert(UB::softmax_ids.end <= UB::used && UB::used == kAivUbUsableBytes - 8192);
    static_assert((Ffts::cube_mask & Ffts::vector_mask) == 0);
    static_assert(Ffts::window_rows == LocalEvent::parts_ready);
    static_assert(Ffts::compressed_ready == 8 && Ffts::joint_stats == 9);
    static_assert(!all_norm_receipt.cross_stage && !all_raw_receipt.cross_stage);
    static_assert(all_norm_receipt.producers <= Geometry::cube_workers);
    static_assert(all_raw_receipt.producers == Geometry::cube_workers);
};

struct SourceMlaContract {
    static constexpr int layers = 8;
    static constexpr int l1_bytes = kAicL1Bytes;
    static constexpr int ub_bytes = kAivUbUsableBytes;

    struct Geometry {
        static constexpr int world = MlaGlobalContract::world;
        static constexpr int producer_lanes = 8;
        static constexpr int scan_slots = 2;
        static constexpr int scan_splits = 4;
        static constexpr int scan_producers = 2 * scan_splits;
        static constexpr int topk_per_stripe = 320;
        static constexpr int archive_panel_words = 320;
        static constexpr int local_top_pool = 2048;
        static constexpr int peer_tree_arity = 2;
        static constexpr int source_phases = 6;
        static constexpr int max_ranks = 8;
        static constexpr int scan_rows = 8;
        static constexpr int heads = 8;
        static constexpr int index_heads = 32;
        static constexpr int hidden = kHiddenSize;
        static constexpr int query_width = 1280;
        static constexpr int dim = 128;
        static constexpr int long_keys = 64;
        static constexpr int wide_keys = 128;
        static constexpr int coarse = 8;
        static constexpr int top = 512;
        static constexpr int page_rows = 128;
        static constexpr int page_capacity = 16384;
        static constexpr int coarse_drop = 8;
        static constexpr int archive_seed = 16384;
        static constexpr int archive_stride = 32;
        static constexpr int archive_record_bytes = 68;
        static constexpr int archive_panel_bytes = wide_keys * archive_record_bytes;
        static constexpr int rolling_keys = archive_seed / max_ranks;
        static constexpr int rolling_payload_bytes = rolling_keys * 32;
        static constexpr int rolling_scale_bytes = rolling_keys * 4;
        static constexpr int rolling_stripe_bytes = 2 * (rolling_payload_bytes + rolling_scale_bytes);
    };

    struct L1 {
        static constexpr MlaLease wide_payload{128 * 1024,
                                                128 * 1024 + 4 * Geometry::archive_panel_bytes};
        static constexpr int wide_payload_base = wide_payload.begin;
        static constexpr int wide_payload_slots = 4;
        static constexpr int wide_payload_required_end = wide_payload.begin +
            2 * Geometry::scan_slots * Geometry::archive_panel_bytes;
    };

    struct UB {
        static constexpr int dot_bytes = Geometry::heads * Geometry::wide_keys * sizeof(uint16_t);
        static constexpr MlaLease dots{224 * 1024, 224 * 1024 + Geometry::scan_slots * dot_bytes};
        static constexpr int raw_stride = 96;
        static constexpr int raw_slot_bytes = Geometry::long_keys * (raw_stride + sizeof(uint32_t)) +
            sizeof(int32_t) * 2 * Geometry::long_keys / Geometry::coarse;
        static constexpr int raw_base = Geometry::scan_slots * Geometry::heads * Geometry::long_keys * sizeof(uint16_t);
        static constexpr MlaLease raw{raw_base, raw_base + 2 * Geometry::scan_slots * raw_slot_bytes};
        static constexpr int factor_base = raw.end;
        static constexpr int sort_base = 64 * 1024;
        static constexpr int score_words = 2 * Geometry::local_top_pool;
        static constexpr int score_bytes = score_words * sizeof(uint32_t);
        static constexpr int selected_base = 7 * score_bytes;
        static constexpr int runs_base = sort_base + selected_base;
        static constexpr int coarse_base = runs_base + score_bytes;
        static constexpr int plan_base = 48 * 1024;
        static constexpr int mask_base = plan_base + 512 * sizeof(uint32_t);
        static constexpr int tail_base = 184 * 1024;
        static constexpr int pages_base = 144 * 1024;
        static constexpr int selected_bytes = score_bytes;
        static constexpr int used = 248 * 1024;
        static constexpr int online_base = 196608;
        static constexpr int online_stats_base = online_base + 5 * 2048;
        static constexpr int online_sum_base = 207360;
        static constexpr int online_state_base = 209408;
        static constexpr int online_small_sum_base = 24576;
        static constexpr int online_bank_base = 26624;
        static constexpr int online_bank_stride = 8192;
        static constexpr int online_state_scratch = 2048;
        static constexpr int online_cos_scratch = 2304;
        static constexpr int online_sin_scratch = 2432;
        static constexpr int online_bf_scratch = 2560;
        static constexpr int online_payload_scratch = 3584;
        static constexpr int online_codes_scratch = 4096;
        static constexpr int compression_score_base = 100 * 1024;
        static constexpr int compression_acc_base = 16 * 1024;
    };

    struct LocalEvent {
        static constexpr int packed = 14;
        static constexpr int indexed = 12;
        static constexpr int main = 13;
        static constexpr int pool = 14;
        static constexpr int key_free = 3;
        static constexpr int query = 11;
        static constexpr int source_query = query;
        static constexpr int index_projection = 2;
        static constexpr int source_projection = 1;
        static constexpr int query_input = 5;
        static constexpr int query_received = 6;
        static constexpr int raw_local = 0;
        static constexpr int window_local = 7;
        static constexpr int qnorm_ready = 8;
        static constexpr int qb_l1_retired = 15;
        static constexpr int source_live_index_ready = 8;
        static constexpr int source_offers = source_live_index_ready;
        static constexpr int scores_ready = 6;
        static constexpr int archive_receipt_free = 8;
        static constexpr int data_ready = 4;
        static constexpr int source_heads_ready = 8;
        static constexpr int merge_ready = 9;
        static constexpr int oa_output_ready = 11;
        static constexpr int merge_payload_flag = 0;
        static constexpr int ob_group_flag = 4;
    };

    struct Phase {
        static constexpr int projection = 0;
        static constexpr int prepare = 1;
        static constexpr int scan = 2;
        static constexpr int local_top = 3;
        static constexpr int peer_merge = 4;
        static constexpr int publish = 5;
    };

    struct Select {
        static constexpr int query_half = 4 * Geometry::index_heads;
        static constexpr int panel_keys = 256;
        static constexpr int key_slots = 4;
        static constexpr int key_slot_bytes = 65536;
        static constexpr int bits_offset = 247808;
        static constexpr int valid_offset = 248832;
        static constexpr int page8_dot_bytes = 128 * panel_keys * sizeof(uint16_t);
        static constexpr int page8_cache_base = 2 * page8_dot_bytes;
        static constexpr int page8_cache_columns = 14336;
        static constexpr int page8_hist_base = page8_cache_base + 4 * page8_cache_columns * sizeof(uint16_t);
        static constexpr int weight_base = 249856;
    };

    struct Receipt {
        int producers;
        int consumers;
        bool cross_stage;
    };

    static constexpr Receipt source_live_index_receipt{8, 8, false};
    static constexpr Receipt scores_receipt{8, 2, false};
    static constexpr Receipt selected_receipt{8, 8, false};
    static constexpr Receipt peer_offer_receipt{8, 8, true};

    static_assert(layers == 8);
    static_assert(Geometry::scan_slots >= 2);
    static_assert(Geometry::topk_per_stripe * Geometry::producer_lanes <= Geometry::local_top_pool * 2);
    static_assert(Geometry::archive_panel_bytes == 128 * 68);
    static_assert(Geometry::rolling_keys * Geometry::max_ranks == Geometry::archive_seed);
    static_assert(L1::wide_payload_required_end <= l1_bytes);
    static_assert(L1::wide_payload.end <= l1_bytes);
    static_assert(UB::dots.end <= ub_bytes);
    static_assert(UB::raw.end <= UB::sort_base);
    static_assert(UB::sort_base < UB::runs_base && UB::runs_base < UB::coarse_base);
    static_assert(UB::mask_base < UB::tail_base && UB::tail_base < UB::used);
    static_assert(UB::pages_base + Geometry::page_capacity * sizeof(uint32_t) <= ub_bytes);
    static_assert(LocalEvent::source_live_index_ready == LocalEvent::source_offers);
    static_assert(LocalEvent::scores_ready + 2 == LocalEvent::archive_receipt_free);
    static_assert(!source_live_index_receipt.cross_stage && peer_offer_receipt.cross_stage);
    static_assert(source_live_index_receipt.producers == Geometry::producer_lanes);
    static_assert(Geometry::scan_producers == 2 * Geometry::scan_splits);
    static_assert(Select::query_half == 128 && Select::key_slots * Select::key_slot_bytes < l1_bytes);
    static_assert(Select::page8_hist_base + 4 * 512 <= ub_bytes);
};

// Short aliases make device headers readable without introducing runtime
// objects.  They intentionally retain the explicit contract names above for
// static-analysis tools and host-side audits.
namespace mla_local_contract {
using Global = MlaGlobalContract;
using Reuse = ReuseMlaContract;
using Source = SourceMlaContract;
}

}  // namespace dsv41_k7
