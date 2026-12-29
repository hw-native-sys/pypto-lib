// Copyright (c) PyPTO Contributors.
#pragma once

// Standalone CCE kernels export kernel_entry. The persistent TU includes the
// same sources under private names, often only for their lower-level helpers.
// CCE fat-object linking keeps every external definition, even unused ones.
#ifdef DSV41_K7_RESIDENT
#define DSV41_KERNEL_ENTRY extern "C" __aicore__ inline void kernel_entry
#else
#define DSV41_KERNEL_ENTRY extern "C" __aicore__ void kernel_entry
#endif
