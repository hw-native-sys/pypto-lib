// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Dedicated fused 32-cluster full-occupancy MIX Routed W13 + W2 kernel.
//
// M5 physical split by shared ABI, Cube W13/W2 and Vector epilogue.
#pragma once
#include "routed_mx4_epilogue_common.hpp"
#include "routed_mx4_epilogue_cube.hpp"
#include "routed_mx4_epilogue_vector.hpp"
