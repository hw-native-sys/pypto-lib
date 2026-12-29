// Copyright (c) PyPTO Contributors.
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
