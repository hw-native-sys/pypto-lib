// Copyright (c) PyPTO Contributors.
#pragma once
#include <dsv41_k7/mla_local_contract.hpp>

#include <cstdint>

namespace track3::indexer {

#ifdef __CCE_AICORE__
__aicore__
#endif
inline uint32_t attention_page(uint32_t id, uint32_t page_rows) {
    if (page_rows == 64) return id >> 6;
    if (page_rows == 128) return id >> 7;
    return id / page_rows;
}

struct AttentionGeometry {
    uint32_t anchor;
    uint32_t ratio;
    uint32_t page_rows;
    uint32_t table_entries;
    uint32_t committed_rows;
};

template <typename FetchPage>
#ifdef __CCE_AICORE__
__aicore__
#endif
inline int32_t resolve_attention_id(const AttentionGeometry& g, int32_t id, int token,
                                    const FetchPage& table) {
    if (id < 0) return -1;
    const uint32_t end = (static_cast<uint32_t>(id) + 1) * g.ratio - 1;
    if (end > g.anchor + token) return -1;
    if (end >= g.anchor) return static_cast<int32_t>(g.committed_rows + end - g.anchor);
    const auto page = attention_page(static_cast<uint32_t>(id), g.page_rows);
    if (page >= g.table_entries) return -1;
    const int32_t block = table(page);
    if (block < 0) return -1;
    const auto slot = static_cast<uint64_t>(block) * g.page_rows + id - page * g.page_rows;
    return slot < g.committed_rows ? static_cast<int32_t>(slot) : -1;
}

}  // namespace track3::indexer
