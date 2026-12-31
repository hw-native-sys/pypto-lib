// SPDX-License-Identifier: Apache-2.0
#include "grouped_attention.h"
extern "C" __aicore__ void kernel_entry(__gm__ int64_t *args) {
  grouped_attention<8, false>(args);
}
