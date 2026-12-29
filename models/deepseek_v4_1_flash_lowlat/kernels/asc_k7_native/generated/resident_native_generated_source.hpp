namespace dsv41::aux {
template <typename Window, bool PackedNz = false>
__aicore__ inline void run_source_overlapped(const __gm__ SourceArgs& args, const Window& window)
{
    const auto start = get_sys_cnt();
    const int block = get_block_idx();
    constexpr uint64_t pending_score = 0;
    constexpr bool sharded = false;
    constexpr bool FixedS8 = false;
    constexpr bool Tp8Window = false;
    [[maybe_unused]] const NoSourceWindow overlap{};
    [[maybe_unused]] const NoSourceTrace trace{};
    window.score_index();
    // The K7 dispatcher admits only eight active rows. Prepare writes the same
    // width into request[1], and resident_attention always supplies the window.
    // SourceBridge therefore takes FixedS8 for every eligible TP8 long scan.
    const bool long_scan = FixedS8 || (!Tp8Window && source_scan::long_scan_eligible(args));
    const bool sharded_path = FixedS8 || sharded;
    const bool stream_scan = FixedS8 && overlap.source_front;
    const bool fused_pack = sharded_path;
#if defined(__DAV_CUBE__)
    if (!overlap.source_front && pending_score && block >= 30)
        source_projection::score_panel<PackedNz>(pointer<int64_t>(pending_score), block - 30);
#endif
#if defined(__DAV_VEC__)
    if (!overlap.source_front && role() == 2 && args.query != 0) source_query::mk_aux_source_query(pointer<int64_t>(args.query));
#endif
    if (args.reindex == 0) {
#if defined(__DAV_CUBE__)
        if (!overlap.source_front) {
        if (pending_score) {
            if (args.ratio == 2) source_pair::project_latent<true, true, PackedNz>(pointer<int64_t>(args.pair), block);
            else source_pair::project_latent<false, true, PackedNz>(pointer<int64_t>(args.latent_projection), block);
        } else {
            if (args.ratio == 2) source_pair::project_latent<true, true, PackedNz>(pointer<int64_t>(args.pair), block);
            else source_pair::project_latent<false, true, PackedNz>(pointer<int64_t>(args.latent_projection), block);
        }
        }
#endif
        if (!overlap.source_front) join();
        if constexpr (FixedS8) {
            retire_source_producers<PackedNz>(args, overlap, block, trace, stream_scan);
#ifdef __DAV_VEC__
            if (stream_scan) {
                PtoSetWaitFlag<PIPE_MTE3, PIPE_S>();
                dsb(DSB_DDR);
                ffts_cross_core_sync(PIPE_MTE3, pto::getFFTSMsg(0x0, source_scan::SourceLiveIndexReady));
            }
#endif
        } else
        {
#if defined(__DAV_VEC__)
        if (role() == 1 && block < M) pool_row(args, block);
#endif
        join();
#if defined(__DAV_CUBE__)
        auto* index = pointer<int64_t>(args.index_projection);
        if constexpr (PackedNz) {
            source_projection::score_panel<true>(index, block);
        } else {
            source_projection::mk_aux_source_projection(index);
        }
#endif
        window.before_publish();
#if defined(__DAV_VEC__)
        if (fused_pack && role() == 2) {
            source_pack::prescan::pack_kv_vector_chunk(pointer<int64_t>(args.publish), block);
        }
#endif
        join();
#if defined(__DAV_VEC__)
        if (role() == 1 && block < args.rows) {
            index_row(args, block);
            if (fused_pack) {
                source_pack::prescan::pack_index_vector_from_ub(pointer<int64_t>(args.publish), block, NormalisedUb);
            }
        }
#endif
        if (!fused_pack) {
            join();
#if defined(__DAV_VEC__)
            if (role() == 1) source_pack::mk_aux_source_pack(pointer<int64_t>(args.publish));
#endif
        }
        }
    }
#if defined(__DAV_VEC__)
    if (!FixedS8 && role() == 1 && block < args.rows && args.reindex != 0) {
        auto* packet = pointer<int64_t>(args.plan);
        if (long_scan) {
            source_scan::plan_long_scan(packet, block);
        } else {
            source_plan::mk_aux_source_plan(packet);
            if (::dsv41::load_device_i32(pointer<int32_t>(args.request)) < 1153) certify_bitmap_plan(packet, block);
        }
    }
#endif
    if (stream_scan) {
        pipe_barrier(PIPE_ALL);
    } else join();
#if defined(__DAV_VEC__)
    const bool reindex_mask = !FixedS8 && args.reindex != 0 && args.rows <= M && args.coarse_enabled == 0;
    const int blocks = reindex_mask ? compact_peer_blocks(args) : 0;
    const int anchor = reindex_mask ? ::dsv41::load_device_i32(pointer<int32_t>(args.request)) : -1;
    const bool fine_bits = blocks > 0 && anchor >= 0 && anchor < 1153 && fine_bitmap_eligible(args, anchor);
#endif
    if (long_scan) {
        if (sharded_path) {
            auto* scan = pointer<int64_t>(args.scan);
            [[maybe_unused]] const auto panels = source_scan::run_wide_scan(args, block, {}, pointer<uint8_t>(scan[20]), stream_scan && !args.reindex);
#if defined(__DAV_CUBE__) && DSV41_PROFILE_MODE == 1
#endif
        } else
            source_scan::run_long_scan(args, block);
    } else if (block < args.rows && role() != 2) {
        auto* scan = pointer<int64_t>(args.scan);
#if defined(__DAV_VEC__)
        if (args.reindex != 0) {
            auto* fine_out = fine_bits ? bitmap_slot<512>(args.fine, args.fine.rank, args.rows, block) : nullptr;
            source_scan::run_coalesced(scan, fine_out);
        } else {
            source_scan::mk_aux_source_scan(scan);
        }
#else
        if (args.reindex != 0) source_scan::run_coalesced(scan);
        else source_scan::mk_aux_source_scan(scan);
#endif
    }
#if defined(__DAV_CUBE__)
    if (stream_scan && !args.reindex && block >= ::resident::TargetRows) {
        wait_flag_dev(PIPE_S, pto::SYNC_AIC_FLAG);
        wait_flag_dev(PIPE_S, SourceIndexProjected);
    }
#endif
    if (stream_scan) {
        // The per-bank ScoresReady tickets order all vector sort reads.
        // Only the AIV cohort produces the sorted runs consumed by top.
#ifdef __DAV_CUBE__
        pipe_barrier(PIPE_ALL);
        dsb(DSB_DDR);
#endif
        dsv41_k7::runtime::t8::release_vector_stores();
    } else
        join();
    if (long_scan) {
#if defined(__DAV_VEC__)
        source_scan::finish_long_scan(args, block);
#endif
        join();
    }
    if (args.reindex != 0) window(false, args.coarse_enabled != 0);
    join();
    window(true, args.coarse_enabled != 0);
#if defined(__DAV_VEC__)
    if (!Tp8Window && !FixedS8 && args.fine.ranks == 1) {
        if (role() == 1 && block < args.rows) {
            source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_fine));
            if (args.coarse_enabled != 0) source_merge::mk_aux_source_merge(pointer<int64_t>(args.merge_coarse));
        }
    } else {
        const int peer_blocks = FixedS8 ? 0 : (reindex_mask ? blocks : compact_peer_blocks(args));
        const int rows = args.rows;
        if (peer_blocks > 0 && rows <= M) {
            if (role() == 2) {
                if (block < MaxRanks) {
                    if (fine_bits) send_bitmap<512, FineBitmapWords>(args.fine, rows, block);
                    else
                    if (peer_blocks <= 8) send_compact<512, 64>(args.fine, args.local_top, rows, block);
                    else send_compact<512, 128>(args.fine, args.local_top, rows, block);
                } else if (args.coarse_enabled != 0) {
                    send_compact<2048, 16>(args.coarse, args.local_pool, rows, block - MaxRanks);
                }
            } else if (block < rows) {
                if (fine_bits) merge_bitmap<512, FineBitmapWords>(pointer<int64_t>(args.merge_fine), args.fine, block);
                else
                if (peer_blocks <= 8) merge_compact<512, 64>(pointer<int64_t>(args.merge_fine), args.fine, block);
                else merge_compact<512, 128>(pointer<int64_t>(args.merge_fine), args.fine, block);
            } else if (args.coarse_enabled != 0 && block >= M && block - M < rows) {
                merge_compact<2048, 16>(pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
            }
        } else
        {
            if (role() == 2) {
                if (block < MaxRanks) {
                    if (long_scan) source_scan::send_long_prefix(args.fine, block);
                    else send_index<8192>(args.fine, args.local_top, args.rows * 1024, block);
                } else if (args.coarse_enabled != 0) {
                    if (long_scan)
                        source_scan::send_long_pool(args.coarse, block - MaxRanks);
                    else
                        send_index<8192>(args.coarse, args.local_pool, args.rows * 4096, block - MaxRanks);
                }
            }
            if (role() == 1) {
                if (block < args.rows) {
                    if (long_scan)
                        source_scan::merge_long_prefix(pointer<int64_t>(args.merge_fine), args.fine, block, sharded_path);
                    else
                        merge_peer_rows<512>(pointer<int64_t>(args.merge_fine), args.fine, block);
                } else if (args.coarse_enabled != 0 && block >= M && block - M < args.rows) {
                    if (long_scan)
                        source_scan::merge_long_pool(
                            pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
                    else
                        merge_peer_rows<2048>(pointer<int64_t>(args.merge_coarse), args.coarse, block - M);
                }
            }
        }
    }
#endif
    join();
    if (sharded_path) {
#if defined(__DAV_VEC__)
        source_scan::publish_long_fine(pointer<int64_t>(args.merge_fine), block, get_subblockid());
#endif
        join();
    }
    finish(args.receipt, args.fine.epoch, start);
}

}
