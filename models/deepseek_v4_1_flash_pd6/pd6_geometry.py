# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Process-wide DSpark geometry for the PD6 compiler and worker."""

import os


def draft_width():
    value = os.environ.get("PYPTO_V41_DSPARK_K", "5")
    if value not in ("3", "5"):
        raise ValueError("PYPTO_V41_DSPARK_K must be 3 or 5")
    return int(value)


def serving_geometry():
    """Return the native graph profile shared by the compiler and worker."""
    width = draft_width()
    allowed = ("8",) if width == 3 else ("8", "10")
    batch = os.environ.get("PYPTO_V41_DECODE_BATCH", allowed[-1])
    if batch not in allowed:
        raise ValueError(f"PD6 K={width} requires PYPTO_V41_DECODE_BATCH={' or '.join(allowed)}")
    return width, int(batch)
