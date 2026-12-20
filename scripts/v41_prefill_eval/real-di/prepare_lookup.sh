# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# The reference has its own tokenizer compression and hash metadata library.
# The CPU process must not initialize an NPU or use the PyPTO Python runtime.
set -eo pipefail
if [[ -n "${PREFILL_DI_ENV:-}" ]]; then source "$PREFILL_DI_ENV"; fi
export PYTHONPATH="$PREFILL_DI_SOURCE:$PREFILL_DI_SOURCE/examples:${PYTHONPATH:-}"
export TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONDONTWRITEBYTECODE=1
exec "$PREFILL_DI_PYTHON" -u "$(dirname "$0")/real_engram.py"
