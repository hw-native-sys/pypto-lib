// Copyright (c) PyPTO Contributors.
#pragma once

// Two adjacent head groups occupy a contiguous NZ submatrix. The two
// MTE2 events are independent of the 0/1 MMAD bank rotation. A strided
// payload read always sees eight live rows, with a 16-row local pitch.
template<int FullK, int Half, int Ticket>
__aicore__ inline void load_group(__gm__ F8 *x, __gm__ E8 *scales) {
    static_assert(FullK == 4096 || FullK == 1024);
    constexpr int Width = FullK / 2;
    constexpr int Col = Half * Width;
    constexpr int ScaleOffset = SACT_BASE + Half * (FullK == 4096 ? 1024 : 512);
    using Live = Tile<TileType::Mat, F8, 16, Width, BLayout::ColMajor, 8, Width, SLayout::RowMajor, 512>;
    Live live;
    TASSIGN(live, ACT_BASE + 16 * Col);
    ND<F8, 8, Width, FullK> source(x + Col);
    wait_flag_dev(PIPE_MTE2, Ticket);
    TLOAD(live, source);
    if constexpr (FullK == 4096) {
        // Four heads x sixteen rows x sixteen codes. Padded GM rows are
        // still 64 B. Only the current four heads have been released.
        // [63:48] is the L1 stride in 32-byte blocks, [15:0] the
        // matrix count. A half changes only the count, never the pitch.
        constexpr uint64_t headStride = (16 * 16) / 32;
        constexpr uint64_t heads = Width / 512;
        constexpr uint64_t nz = (headStride << 48) | (8ULL << 32) | (1ULL << 16) | heads;
        static_assert(heads * headStride * 32 == 1024);
        set_mte2_nz_para(nz);
        copy_gm_to_cbuf_multi_dn2nz(reinterpret_cast<__cbuf__ uint16_t *>(ScaleOffset),
                                    reinterpret_cast<__gm__ uint16_t *>(scales + Half * 4096), 0, 64,
                                    static_cast<uint8_t>(TLoadL2Hint::NormalFirstVictim), 8, 16, 1024, false);
    } else {
        Tile<TileType::Mat, uint8_t, 1, 512, BLayout::RowMajor, 1, 512, SLayout::NoneBox> lines;
        TASSIGN(lines, ScaleOffset);
        ND<uint8_t, 1, 512> bytes(reinterpret_cast<__gm__ uint8_t *>(scales) + Half * 512);
        TLOAD(lines, bytes);
    }
    set_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
}

template<int FullK, int Low, int High>
__aicore__ inline void group_inputs(Mat<16, FullK> &x, ScaleA<FullK> &sx, __gm__ F8 *input, __gm__ E8 *scales) {
    TASSIGN(x, ACT_BASE);
    TASSIGN(sx, SACT_BASE);
    load_group<FullK, 0, Low>(input, scales);
    load_group<FullK, 1, High>(input, scales);
}

template<int FullK, int Half>
__aicore__ inline void extract_group() {
    constexpr int Width = FullK / 2;
    constexpr int Base = Half * 16 * Width;
    static_assert(Base + 16 * Width <= 65536);
    Mat<16, Width> source;
    Tile<TileType::Left, F8, 16, Width, BLayout::ColMajor, 16, Width, SLayout::RowMajor, 512> left;
    TASSIGN(source, ACT_BASE + Base);
    TASSIGN(left, Base);
    wait_flag(PIPE_MTE2, PIPE_MTE1, static_cast<event_t>(Half));
    TEXTRACT(left, source, 0, 0);
    if constexpr (FullK == 4096) {
        ScaleA<Width> codes;
        TASSIGN(codes, SACT_BASE + Half * 1024);
        stage_left_scales<Width, 512, Base / 16>(codes);
    }
}
