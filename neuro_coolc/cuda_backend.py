"""Lazy native CUDA-extension loader with a non-fatal compiler fallback."""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path
from typing import Any

import torch


_EXTENSION: Any | None = None
_LOAD_ATTEMPTED = False
_LOAD_ERROR: str | None = None


def _load_extension() -> Any | None:
    global _EXTENSION, _LOAD_ATTEMPTED, _LOAD_ERROR
    if _LOAD_ATTEMPTED:
        return _EXTENSION
    _LOAD_ATTEMPTED = True
    if not torch.cuda.is_available():
        return None
    if shutil.which("nvcc") is None:
        _LOAD_ERROR = "nvcc was not found on PATH"
        return None

    source = Path(__file__).parent / "csrc" / "neuro_cuda.cu"
    if not source.is_file():
        _LOAD_ERROR = f"CUDA extension source is missing: {source}"
        warnings.warn(_LOAD_ERROR, RuntimeWarning, stacklevel=2)
        return None

    try:
        from torch.utils.cpp_extension import load

        _EXTENSION = load(
            name="neuro_coolc_cuda_v1",
            sources=[str(source)],
            extra_cuda_cflags=["-O3", "--use_fast_math"],
            with_cuda=True,
            verbose=os.environ.get("NEURO_COOLC_BUILD_VERBOSE") == "1",
        )
    except Exception as exc:
        _LOAD_ERROR = f"{type(exc).__name__}: {exc}"
        warnings.warn(
            "Neuro-CoolC native CUDA extension could not be built; falling back "
            f"to Triton/PyTorch. {_LOAD_ERROR}",
            RuntimeWarning,
            stacklevel=2,
        )
    return _EXTENSION


def cuda_ext_ready(weights: torch.Tensor) -> bool:
    """Return whether the native extension can serve this CUDA tensor."""
    if (
        not isinstance(weights, torch.Tensor)
        or not weights.is_cuda
        or weights.ndim != 2
        or weights.dtype not in (torch.float16, torch.bfloat16, torch.float32)
    ):
        return False
    return _load_extension() is not None


def extension_load_error() -> str | None:
    """Return the cached reason that native extension loading was unavailable."""
    return _LOAD_ERROR


@torch.no_grad()
def launch_coolc_quant_step_cuda(
    weights: torch.Tensor,
    gradients: torch.Tensor,
    active_rows: torch.Tensor,
    row_lr_scales: torch.Tensor,
    m_q: torch.Tensor,
    v_q: torch.Tensor,
    m_scale: torch.Tensor,
    v_scale: torch.Tensor,
    lr: float,
    beta1: float,
    beta2: float,
    eps: float,
    weight_decay: float,
    bias1: float,
    bias2_sqrt: float,
    protect_orthogonal: bool,
) -> tuple[float, float]:
    extension = _load_extension()
    if extension is None:
        reason = _LOAD_ERROR or "native CUDA extension is unavailable"
        raise RuntimeError(reason)
    (metrics,) = extension.coolc_quant_step_cuda(
        weights,
        gradients,
        active_rows,
        row_lr_scales,
        m_q,
        v_q,
        m_scale,
        v_scale,
        lr,
        beta1,
        beta2,
        eps,
        weight_decay,
        bias1,
        bias2_sqrt,
        protect_orthogonal,
    )
    if metrics.numel() == 0:
        return 100.0, 0.0
    averages = metrics.mean(dim=0)
    return float(averages[0].item() * 100.0), float(averages[1].item())


__all__ = [
    "cuda_ext_ready",
    "extension_load_error",
    "launch_coolc_quant_step_cuda",
]
