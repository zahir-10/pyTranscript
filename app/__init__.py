"""Voice API package."""

from __future__ import annotations

import os
import sys

# On macOS, torch and ctranslate2 each bundle libiomp5.dylib; allow co-existence
# and default OpenMP threads to 1 before either library initializes so ATen
# operations (such as Kokoro's weight_norm) do not deadlock or crash.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
