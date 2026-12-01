// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.


#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace resident::host {

inline constexpr int Banks = 2;
inline constexpr int ProbeRows = 6;
inline constexpr int TileRows = 16;
inline constexpr int History = 3;
inline constexpr int Heads = 24;
inline constexpr int HeadWidth = 256;
inline constexpr int Group = 32;
inline constexpr int Width = Heads * HeadWidth;
inline constexpr int PayloadBytes = TileRows * Width;
inline constexpr int ScaleBytes = PayloadBytes / Group;
inline constexpr int BankBytes = PayloadBytes + ScaleBytes;
inline constexpr int Vocabulary = 129280;

struct TableSpan {
    const char *file;
    uint64_t weight;
    uint64_t scales;
    uint64_t rows;
};

class Table {
public:
    explicit Table(const TableSpan &span)
        : weight_(span.weight), scales_(span.scales), rows_(span.rows)
    {
        const int fd = open(span.file, O_RDONLY | O_CLOEXEC);
        if (fd < 0) throw std::runtime_error("Open Engram table");
        struct stat statbuf {};
        if (fstat(fd, &statbuf) != 0 || statbuf.st_size <= 0) {
            close(fd);
            throw std::runtime_error("Stat Engram table");
        }
        size_ = statbuf.st_size;
        if (weight_ > size_ || rows_ > (size_ - weight_) / HeadWidth
            || scales_ > size_ || rows_ > (size_ - scales_) / (HeadWidth / Group)) {
            close(fd);
            throw std::runtime_error("Truncated Engram table");
        }
        void *mapping = mmap(nullptr, size_, PROT_READ, MAP_SHARED, fd, 0);
        close(fd);
        if (mapping == MAP_FAILED) throw std::runtime_error("Map Engram table");
        data_ = static_cast<const uint8_t *>(mapping);
        madvise(mapping, size_, MADV_RANDOM);
    }

    Table(const Table &) = delete;
    Table &operator=(const Table &) = delete;

    ~Table()
    {
        munmap(const_cast<uint8_t *>(data_), size_);
    }

    uint64_t rows() const { return rows_; }
    const uint8_t *weight(uint64_t row) const { return data_ + weight_ + row * HeadWidth; }
    const uint8_t *scales(uint64_t row) const { return data_ + scales_ + row * (HeadWidth / Group); }

private:
    const uint8_t *data_;
    size_t size_;
    uint64_t weight_, scales_, rows_;
};

// E4M3FN uses a finite exponent-15 range ending in 448 and one NaN code.
inline float magnitude(int byte)
{
    const int exponent = byte >> 3;
    const int fraction = byte & 7;
    return exponent ? std::ldexp(static_cast<float>(8 + fraction), exponent - 10)
                    : std::ldexp(static_cast<float>(fraction), -9);
}

inline float round_bf16(float value)
{
    uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

struct Quantization {
    uint8_t code;
    std::array<uint8_t, 128> payload;
};

// Tabulate the checkpoint dequantization, BF16 round and upward MX quantization
// for each source E8M0 code and group maximum. The sign is preserved on output.
inline const auto &requantization()
{
    static const auto tables = [] {
        auto result = std::make_unique<std::array<std::array<Quantization, 127>, 255>>();
        std::array<float, 126> midpoints;
        for (int i = 0; i < 126; ++i) midpoints[i] = (magnitude(i) + magnitude(i + 1)) * 0.5f;
        for (int code = 0; code < 255; ++code) {
            std::array<float, 127> values;
            for (int i = 0; i < 127; ++i) values[i] = round_bf16(std::ldexp(magnitude(i), code - 127));
            for (int high = 0; high < 127; ++high) {
                auto &table = (*result)[code][high];
                if (!std::isfinite(values[high])) {
                    table.code = 255;
                    continue;
                }
                const float ratio = std::max(values[high], 1e-4f) * (1.0f / 448.0f);
                const int scale = std::clamp(static_cast<int>(std::ceil(std::log2(double{ratio}))) + 127, 0, 254);
                table.code = scale;
                for (int i = 0; i <= high; ++i) {
                    const float normalized = std::ldexp(values[i], 127 - scale);
                    const auto at = std::lower_bound(midpoints.begin(), midpoints.end(), normalized);
                    const int bin = at - midpoints.begin();
                    table.payload[i] = bin + (at != midpoints.end() && *at == normalized && (bin & 1));
                }
            }
        }
        return result;
    }();
    return *tables;
}

class Engram {
public:
    Engram(const TableSpan *tables, const int64_t *vocabulary, const int64_t *multipliers,
           const int64_t *buckets, int64_t pad)
        : tables_{Table(tables[0]), Table(tables[1])}, pad_(pad)
    {
        std::copy_n(vocabulary, Vocabulary, vocabulary_.begin());
        for (int bank = 0; bank < Banks; ++bank) {
            std::copy_n(multipliers + bank * (History + 1), History + 1, multipliers_[bank].begin());
            uint64_t offset = 0;
            for (int head = 0; head < Heads; ++head) {
                const auto bucket = buckets[bank * Heads + head];
                if (bucket <= 0 || uint64_t(bucket) > tables_[bank].rows() - offset)
                    throw std::runtime_error("Invalid Engram hash buckets");
                offsets_[bank][head] = offset;
                buckets_[bank][head] = bucket;
                offset += bucket;
            }
        }
        requantization();
    }

    static void initialize_output(uint8_t *out, int rows)
    {
        for (int bank = 0; bank < Banks; ++bank) {
            auto *payload = out + bank * BankBytes;
            std::memset(payload + rows * Width, 0, (TileRows - rows) * Width);
            std::memset(payload + PayloadBytes, 127, ScaleBytes);
        }
    }

    bool gather(const int32_t *tokens, int rows, const int32_t *prior, int prior_count,
                uint8_t *out, uint64_t *hashes, int selected_row = -1, int selected_bank = -1) const
    {
        if (rows < 1 || rows > ProbeRows || prior_count < 0 || prior_count > History) return false;
        std::array<uint64_t, History + ProbeRows> ids;
        ids.fill(pad_);
        for (int i = 0; i < prior_count + rows; ++i) {
            const int32_t id = i < prior_count ? prior[i] : tokens[i - prior_count];
            if (id < 0 || id >= Vocabulary) return false;
            ids[History - prior_count + i] = vocabulary_[id];
        }
        if (selected_row >= rows || selected_bank >= Banks) return false;
        if (selected_row < 0) initialize_output(out, rows);
        const int first = selected_row < 0 ? 0 : selected_row;
        const int end = selected_row < 0 ? rows : selected_row + 1;
        const auto &quant = requantization();
        const int first_bank = selected_bank < 0 ? 0 : selected_bank;
        const int end_bank = selected_bank < 0 ? Banks : selected_bank + 1;
        for (int bank = first_bank; bank < end_bank; ++bank) {
            auto *payload = out + bank * BankBytes;
            auto *scales = payload + PayloadBytes;
            for (int row = first; row < end; ++row) {
                const auto &table = tables_[bank];
                uint64_t hash = ids[row + History] * multipliers_[bank][0];
                for (int shift = 1; shift <= History; ++shift) {
                    hash ^= ids[row + History - shift] * multipliers_[bank][shift];
                    for (int head = (shift - 1) * (Heads / History); head < shift * (Heads / History); ++head) {
                        const uint64_t index = offsets_[bank][head] + hash % buckets_[bank][head];
                        if (hashes) hashes[(bank * rows + row) * Heads + head] = index;
                        const auto *source = table.weight(index);
                        const auto *source_scales = table.scales(index);
                        auto *dest = payload + row * Width + head * HeadWidth;
                        for (int group = 0; group < HeadWidth / Group; ++group) {
                            const uint8_t *src = source + group * Group;
                            uint8_t maximum = 0;
                            for (int k = 0; k < Group; ++k) maximum = std::max(maximum, uint8_t(src[k] & 127));
                            if (maximum == 127 || source_scales[group] == 255) return false;
                            const auto &map = quant[source_scales[group]][maximum];
                            if (map.code == 255) return false;
                            const int column = head * (HeadWidth / Group) + group;
                            scales[(column / 2 * TileRows + row) * 2 + column % 2] = map.code;
#if defined(__aarch64__)
                            const auto table0 = vld1q_u8_x4(map.payload.data());
                            const auto table1 = vld1q_u8_x4(map.payload.data() + 64);
                            const auto absolute = vdupq_n_u8(127);
                            const auto sign = vdupq_n_u8(128);
                            const auto cutoff = vdupq_n_u8(64);
                            for (int offset = 0; offset < Group; offset += 16) {
                                const auto raw = vld1q_u8(src + offset);
                                const auto index = vandq_u8(raw, absolute);
                                const auto lower = vqtbl4q_u8(table0, index);
                                const auto upper = vqtbl4q_u8(table1, vsubq_u8(index, cutoff));
                                const auto mapped = vorrq_u8(vorrq_u8(lower, upper), vandq_u8(raw, sign));
                                vst1q_u8(dest + group * Group + offset, mapped);
                            }
#else
                            for (int k = 0; k < Group; ++k)
                                dest[group * Group + k] = (src[k] & 128) | map.payload[src[k] & 127];
#endif
                        }
                    }
                }
            }
        }
        return true;
    }

private:
    std::array<Table, Banks> tables_;
    uint64_t pad_;
    std::array<int64_t, Vocabulary> vocabulary_;
    std::array<std::array<uint64_t, History + 1>, Banks> multipliers_;
    std::array<std::array<uint64_t, Heads>, Banks> buckets_, offsets_;
};

} // namespace resident::host
