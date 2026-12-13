"""Self-contained Ascend 910B (torch_npu) / NVIDIA CUDA / Apple MPS / CPU compatibility layer.

Import before initializing distributed backends or loading Whisper/Qwen3 models.
Zero external project dependencies.
"""

from __future__ import annotations

import contextlib
import logging
import os
from typing import Iterator, Optional

import torch

logger = logging.getLogger(__name__)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

HAS_NPU: bool = False
try:
    import torch_npu  # type: ignore[import-untyped]

    if hasattr(torch, "npu") and torch.npu.is_available():
        HAS_NPU = True
        try:
            torch.npu.config.allow_internal_format = False
        except Exception:
            pass
except Exception:
    HAS_NPU = False

if not HAS_NPU and torch.cuda.is_available():
    try:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def get_backend_type() -> str:
    """Return active accelerator backend: 'npu', 'cuda', 'mps', or 'cpu'."""
    if HAS_NPU:
        return "npu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_device(device_spec: Optional[str | int | torch.device] = None) -> torch.device:
    """Resolve an integer index or device string into a valid `torch.device` across NPU/CUDA/CPU."""
    backend = get_backend_type()
    if isinstance(device_spec, torch.device):
        if device_spec.type == "cuda" and backend == "npu":
            idx = 0 if device_spec.index is None else device_spec.index
            return torch.device(f"npu:{idx}")
        if device_spec.type in {"cuda", "npu"} and backend == "cpu":
            return torch.device("cpu")
        return device_spec

    if device_spec is None or str(device_spec).strip().lower() in {"", "auto"}:
        if backend in {"npu", "cuda"}:
            return torch.device(f"{backend}:0")
        return torch.device(backend)

    spec_str = str(device_spec).strip().lower()
    if spec_str.isdigit():
        idx = int(spec_str)
        if backend in {"npu", "cuda"}:
            return torch.device(f"{backend}:{idx}")
        return torch.device(backend)

    if spec_str.startswith("cuda") and backend == "npu":
        suffix = spec_str[len("cuda") :]
        return torch.device(f"npu{suffix}" if suffix else "npu:0")

    if spec_str.startswith(("cuda", "npu")) and backend not in {"cuda", "npu"}:
        return torch.device(backend)

    return torch.device(spec_str)


def get_dist_backend() -> str:
    """Return appropriate torch.distributed backend ('hccl' for 910B, 'nccl' for CUDA, 'gloo' for CPU)."""
    backend = get_backend_type()
    if backend == "npu":
        return "hccl"
    if backend == "cuda":
        return "nccl"
    return "gloo"


def set_local_device(local_rank: int) -> torch.device:
    """Bind current process to `local_rank` on NPU or CUDA and return the device."""
    backend = get_backend_type()
    if backend == "npu":
        torch.npu.set_device(local_rank)
        return torch.device(f"npu:{local_rank}")
    if backend == "cuda":
        torch.cuda.set_device(local_rank)
        return torch.device(f"cuda:{local_rank}")
    return torch.device(backend)


def preferred_attn_implementation(force_eager: bool = False) -> str:
    """Select optimal attention backend ('sdpa' on Ascend 910B; flash_attention_2/sdpa on CUDA)."""
    if force_eager:
        return "eager"
    override = os.environ.get("SYNCROLLBACK_ATTN_IMPL", "").strip()
    if override:
        return override
    backend = get_backend_type()
    if backend == "npu":
        return "sdpa"
    if backend == "cuda":
        try:
            import flash_attn  # noqa: F401  # type: ignore[import-untyped]

            return "flash_attention_2"
        except Exception:
            return "sdpa"
    return "sdpa"


def preferred_dtype(device: Optional[torch.device] = None) -> torch.dtype:
    """Return bfloat16 on 910B / Ampere+ CUDA, float32 on CPU/MPS."""
    dev_type = device.type if device is not None else get_backend_type()
    if dev_type in {"npu", "cuda"}:
        return torch.bfloat16
    return torch.float32


@contextlib.contextmanager
def autocast_context(
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
    enabled: bool = True,
) -> Iterator[None]:
    """Portable autocast context manager across NPU, CUDA, and CPU."""
    if not enabled:
        yield
        return
    dev_type = device.type
    target_dtype = dtype or preferred_dtype(device)
    if dev_type in {"npu", "cuda"}:
        with torch.amp.autocast(device_type=dev_type, dtype=target_dtype):
            yield
    elif dev_type == "cpu" and target_dtype == torch.bfloat16:
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            yield
    else:
        yield


def synchronize_device(device: Optional[torch.device] = None) -> None:
    """Synchronize accelerator for accurate computation-aware wall-clock timing."""
    dev_type = device.type if device is not None else get_backend_type()
    if dev_type == "npu":
        torch.npu.synchronize()
    elif dev_type == "cuda":
        torch.cuda.synchronize()


def empty_cache() -> None:
    backend = get_backend_type()
    if backend == "npu":
        torch.npu.empty_cache()
    elif backend == "cuda":
        torch.cuda.empty_cache()


def peak_memory_gb(device: Optional[torch.device] = None) -> float:
    dev_type = device.type if device is not None else get_backend_type()
    if dev_type == "npu":
        return float(torch.npu.max_memory_allocated() / (1024**3))
    if dev_type == "cuda":
        return float(torch.cuda.max_memory_allocated() / (1024**3))
    return 0.0
