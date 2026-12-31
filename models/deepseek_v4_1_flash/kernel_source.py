# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Materialize cached C++ entry points for external kernels."""

import errno
import hashlib
import os
from contextlib import suppress
from pathlib import Path
from tempfile import NamedTemporaryFile


def materialize_kernel_source(text: str, *dependencies: Path) -> Path:
    """Cache an extern entry by its compile-time defines and included kernel sources."""
    digest = hashlib.sha256(text.encode())
    for path in dependencies:
        digest.update(path.name.encode())
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    key = digest.hexdigest()

    def publish(directory: Path) -> Path:
        source = directory / "entry.cpp"
        if source.is_file():
            return source
        directory.mkdir(parents=True, exist_ok=True)
        temporary_path = None
        try:
            with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory, delete=False) as temporary:
                temporary_path = Path(temporary.name)
                temporary.write(text)
            temporary_path.replace(source)
        finally:
            if temporary_path is not None:
                with suppress(OSError):
                    temporary_path.unlink(missing_ok=True)
        return source

    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").resolve()
    try:
        return publish(cache / "pypto-lib" / "native_sources" / key)
    except OSError as error:
        if error.errno not in (errno.EACCES, errno.EPERM, errno.EROFS):
            raise
        build_root = Path(os.environ.get("PYPTO_PROG_BUILD_DIR") or "build_output").resolve()
        return publish(build_root / "native_sources" / key)
