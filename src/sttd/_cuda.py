"""Make the pip-installed CUDA 12 libraries (cuBLAS, cuDNN) visible to CTranslate2.

CTranslate2 dlopen()s libcublas/libcudnn by name. Inside the venv they live under
site-packages/nvidia/*/lib, which is not on the loader path, so load them up front.
Must run before the first CUDA call.
"""

from __future__ import annotations

import ctypes
import glob
import importlib.util
import logging
import os

log = logging.getLogger(__name__)
_done = False


def preload() -> None:
    global _done
    if _done:
        return
    _done = True
    spec = importlib.util.find_spec("nvidia")
    if spec is None or not spec.submodule_search_locations:
        return
    order = ["cuda_nvrtc", "cublas", "cudnn"]
    for base in spec.submodule_search_locations:
        for sub in order:
            libs = sorted(glob.glob(os.path.join(base, sub, "lib", "lib*.so*")))
            # base libraries first so dependants resolve (cublasLt before cublas, cudnn core last)
            libs.sort(key=lambda p: ("cudnn.so" in p, "Lt" not in p))
            for lib in libs:
                try:
                    ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
                except OSError as exc:
                    log.debug("could not preload %s: %s", lib, exc)
