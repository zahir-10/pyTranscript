"""Hardware detection with graceful CPU fallback."""

from __future__ import annotations

import logging
import os
from typing import Any

logger = logging.getLogger(__name__)


def _torch_cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def _ctranslate2_cuda_available() -> bool:
    try:
        import ctranslate2
    except ImportError:
        return False
    try:
        return ctranslate2.get_cuda_device_count() > 0
    except Exception:  # driver present but broken
        return False


def _resolve(preference: str, cuda_available: bool, component: str) -> str:
    if preference == "cpu":
        return "cpu"
    if cuda_available:
        return "cuda"
    if preference == "cuda":
        logger.warning("%s: DEVICE=cuda requested but CUDA is unavailable; falling back to CPU.", component)
    return "cpu"


def torch_device(preference: str) -> str:
    return _resolve(preference, _torch_cuda_available(), "TTS (torch)")


def ctranslate2_device(preference: str) -> str:
    return _resolve(preference, _ctranslate2_cuda_available(), "STT (ctranslate2)")


def device_report() -> dict[str, Any]:
    """Hardware summary for /health. Never raises."""
    report: dict[str, Any] = {
        "cpu_count": os.cpu_count(),
        "cuda_available": False,
        "gpus": [],
    }
    try:
        import torch

        report["torch_version"] = torch.__version__
        if torch.cuda.is_available():
            report["cuda_available"] = True
            report["cuda_version"] = torch.version.cuda
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpu: dict[str, Any] = {
                    "index": idx,
                    "name": props.name,
                    "memory_total_mb": round(props.total_memory / 2**20),
                }
                try:
                    free, _total = torch.cuda.mem_get_info(idx)
                    gpu["memory_free_mb"] = round(free / 2**20)
                except Exception:
                    pass
                report["gpus"].append(gpu)
    except ImportError:
        pass
    except Exception as exc:  # pragma: no cover - defensive
        report["error"] = str(exc)

    try:
        import ctranslate2

        report["ctranslate2_version"] = ctranslate2.__version__
        report["ctranslate2_cuda_devices"] = ctranslate2.get_cuda_device_count()
        report["cuda_available"] = report["cuda_available"] or report["ctranslate2_cuda_devices"] > 0
    except ImportError:
        pass
    except Exception as exc:  # pragma: no cover - defensive
        report["ctranslate2_error"] = str(exc)
    return report
