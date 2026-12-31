// Copyright (c) PyPTO Contributors.
// SPDX-License-Identifier: CANN-Open-Software-License-2.0 AND MIT
// DeepGEMM-Ascend: 3a35326271b069b8b5bf1a754435acd6cc91575b
// DeepSelect: bfa4507d935f17ebfc3d0f00ff7d3c9a4d0e5c18
// Third-party portions are distributed under the following license:
/*
MIT License

Copyright (c) 2026 DeepSeek (DeepGEMM-Ascend)
Copyright (c) 2025 DeepSeek (DeepSelect)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/

#include "paged_score.hpp"

extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {
    if (args[13] == kScore) score<false, true>(args);
    else score<true, true>(args);
}
