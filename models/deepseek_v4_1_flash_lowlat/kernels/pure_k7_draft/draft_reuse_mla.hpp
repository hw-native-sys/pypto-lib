// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Please refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
// Draft reuse MLA, S=7, H=8, D=512, 192 padded keys.
//
// M5 physical split by shared geometry, Cube execution and Vector execution.
// The historical include name remains the only public entry point.
#pragma once
#include "draft_reuse_mla_common.hpp"
#include "draft_reuse_mla_cube.hpp"
#include "draft_reuse_mla_vector.hpp"
