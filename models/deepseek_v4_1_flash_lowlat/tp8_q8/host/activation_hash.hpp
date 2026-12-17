// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
#pragma once
// Call only after stream completion. One digest per live field, with an
// independent line per rank. Private activations stay on this machine.
template <class Lookup>
void hash_activations(Lookup field, const path &folder, int request, int stop, bool terminal) {
    int32_t width = 0;
    field("active_widths").device->read(&width, 4);
    if (width != 8)
        throw std::logic_error("invalid activation width");
    std::ofstream log(folder / "integrity.tsv", std::ios::app);
    log << request << " " << stop << " " << width;
    auto add = [&](const char *key, size_t n) {
        auto &t = field(key);
        if (!t.device || t.nbytes < n)
            throw std::logic_error("digest field extent");
        blob data(n);
        t.device->read(data.data(), n);
        unsigned char digest[SHA256_DIGEST_LENGTH];
        if (!SHA256(data.data(), n, digest))
            throw std::runtime_error("activation digest");
        static const char alphabet[] = "0123456789abcdef";
        log << " " << key << "=";
        for (auto c : digest)
            log << alphabet[c >> 4] << alphabet[c & 15];
    };
    add("state_tokens", 64);
    add("state_meta", 9 * 4);
    add("position_ids", width * 4);
    add("pre_mix", width * 4 * 4);
    add("x_hc", width * 4 * 5120 * 4);
    add("target_hidden_padded", width * 15360 * 2);
    add("draft_head_hidden", 7 * 5120 * 2);
    add("draft_ids", 7 * 4);
    add("confidences", 7 * 4);
    add("state_cache_pool", 3 * 8 * 1024 * 4);
    if (terminal) {
        add("window_cache_pool", field("window_cache_pool").nbytes);
        add("draft_window_cache", field("draft_window_cache").nbytes);
    }
    log << "\n";
    if (!log.good())
        throw std::runtime_error("integrity report");
}
