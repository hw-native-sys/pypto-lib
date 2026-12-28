// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Pure TP8 S8 mixed-core leaf derived from the Track B N288/N96 release.
#pragma once
#include "mk2_tp8_s8_core.hpp"
#if defined(DSV41_MOE_TARGET_LEAF)
#include "kernel_support/hybrid_scatter.hpp"
#else
#include "mk2_tp8_s8_grouped.hpp"
#if defined(DSV41_MOE_DRAFT_LEAF)
#include "kernel_support/draft_direct.hpp"
#include "mk2_tp8_s8_draft.hpp"
#endif
#endif
