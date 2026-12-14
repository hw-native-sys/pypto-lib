# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Load and pack text weights for the Qwen3.5-0.8B checkpoint."""

from functools import partial

from models.qwen3_5_0_8b.config import QWEN3_5_0_8B
from models.qwen3_5_common import hf_weights


load_checkpoint = partial(hf_weights.load_checkpoint, config=QWEN3_5_0_8B, tie_word_embeddings=True)
pack_layers = partial(hf_weights.pack_layers, config=QWEN3_5_0_8B)
stack_weights = partial(hf_weights.stack_weights, config=QWEN3_5_0_8B)
