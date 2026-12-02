"""Fused single-pass INT8/UINT8 Triton kernel for CoolC."""

from __future__ import annotations
import torch

try:
    import triton
    import triton.language as tl
    TRITON_AVAILABLE = True
except ImportError:
    triton = None
    tl = None
    TRITON_AVAILABLE = False

BLOCK_SIZE = 128

if TRITON_AVAILABLE:
    @triton.jit
    def _coolc_quant_step_kernel(
        w_ptr, g_ptr, active_ptr, row_lr_ptr,
        m_q_ptr, v_q_ptr, m_scale_ptr, v_scale_ptr, metrics_ptr,
        n_cols, w_stride, g_stride, m_stride, scale_stride,
        lr, beta1, beta2, eps, weight_decay, bias1, bias2_sqrt,
        protect_orthogonal: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        row_slot = tl.program_id(0)
        block_id = tl.program_id(1)
        row = tl.load(active_ptr + row_slot).to(tl.int64)
        row_scale = tl.load(row_lr_ptr + row_slot).to(tl.float32)
        eff_lr = lr * row_scale

        offsets = tl.arange(0, BLOCK_SIZE)
        dot = tl.full((), 0.0, tl.float32)
        momentum_norm = tl.full((), 0.0, tl.float32)
        raw_row_norm = tl.full((), 0.0, tl.float32)
        for col_offset in range(0, n_cols, BLOCK_SIZE):
            row_cols = col_offset + offsets
            row_mask = row_cols < n_cols
            row_g = tl.load(
                g_ptr + row * g_stride + row_cols,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
            row_g = tl.clamp(
                tl.where(
                    (row_g == row_g) & (tl.abs(row_g) < 1e38),
                    row_g,
                    0.0,
                ),
                -1.0,
                1.0,
            )
            raw_row_norm += tl.sum(row_g * row_g, axis=0)
            if protect_orthogonal:
                row_scale_offset = (
                    row * scale_stride + col_offset // BLOCK_SIZE
                )
                row_m_scale = tl.load(m_scale_ptr + row_scale_offset).to(
                    tl.float32
                )
                row_m = tl.load(
                    m_q_ptr + row * m_stride + row_cols,
                    mask=row_mask,
                    other=0,
                ).to(tl.float32) * (row_m_scale / 127.0)
                dot += tl.sum(row_g * row_m, axis=0)
                momentum_norm += tl.sum(row_m * row_m, axis=0)

        conflict = protect_orthogonal & (row_scale < 0.99) & (dot < 0.0)
        projection_scale = tl.where(
            conflict, dot / (momentum_norm + 1e-6), 0.0
        )
        clean_row_norm = tl.full((), 0.0, tl.float32)
        for col_offset in range(0, n_cols, BLOCK_SIZE):
            row_cols = col_offset + offsets
            row_mask = row_cols < n_cols
            row_g = tl.load(
                g_ptr + row * g_stride + row_cols,
                mask=row_mask,
                other=0.0,
            ).to(tl.float32)
            row_g = tl.clamp(
                tl.where(
                    (row_g == row_g) & (tl.abs(row_g) < 1e38),
                    row_g,
                    0.0,
                ),
                -1.0,
                1.0,
            )
            if protect_orthogonal:
                row_scale_offset = (
                    row * scale_stride + col_offset // BLOCK_SIZE
                )
                row_m_scale = tl.load(m_scale_ptr + row_scale_offset).to(
                    tl.float32
                )
                row_m = tl.load(
                    m_q_ptr + row * m_stride + row_cols,
                    mask=row_mask,
                    other=0,
                ).to(tl.float32) * (row_m_scale / 127.0)
                row_g = tl.where(
                    conflict, row_g - projection_scale * row_m, row_g
                )
            clean_row_norm += tl.sum(row_g * row_g, axis=0)

        cols = block_id * BLOCK_SIZE + offsets
        mask = cols < n_cols

        scale_off = row * scale_stride + block_id
        m_s = tl.load(m_scale_ptr + scale_off).to(tl.float32)
        v_s = tl.load(v_scale_ptr + scale_off).to(tl.float32)

        m_off = row * m_stride + cols
        m = tl.load(m_q_ptr + m_off, mask=mask, other=0).to(tl.float32) * (m_s / 127.0)
        v = tl.load(v_q_ptr + m_off, mask=mask, other=0).to(tl.float32) * (v_s / 255.0)

        w_off = row * w_stride + cols
        g_off = row * g_stride + cols
        g = tl.load(g_ptr + g_off, mask=mask, other=0).to(tl.float32)
        g = tl.clamp(tl.where((g == g) & (tl.abs(g) < 1e38), g, 0.0), -1.0, 1.0)
        g = tl.where(conflict, g - projection_scale * m, g)

        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)

        step = (m / bias1) / (tl.sqrt(tl.maximum(v, 0.0)) / bias2_sqrt + eps)
        w = tl.load(w_ptr + w_off, mask=mask, other=0).to(tl.float32)
        w = w * (1.0 - eff_lr * weight_decay) - eff_lr * step
        tl.store(w_ptr + w_off, w.to(w_ptr.dtype.element_ty), mask=mask)

        new_m_s = tl.maximum(tl.max(tl.abs(m), axis=0), 1e-12)
        new_v_s = tl.maximum(tl.max(v, axis=0), 1e-12)

        m_q = tl.floor(0.5 + tl.clamp((m / new_m_s) * 127.0, -127.0, 127.0)).to(tl.int8)
        v_q = tl.floor(0.5 + tl.clamp((v / new_v_s) * 255.0, 0.0, 255.0)).to(tl.uint8)

        tl.store(m_q_ptr + m_off, m_q, mask=mask)
        tl.store(v_q_ptr + m_off, v_q, mask=mask)
        tl.store(m_scale_ptr + scale_off, new_m_s.to(tl.float16))
        tl.store(v_scale_ptr + scale_off, new_v_s.to(tl.float16))
        if block_id == 0:
            health = tl.where(conflict, 0.0, 1.0)
            logic_gain = tl.maximum(
                0.0, 1.0 - clean_row_norm / (raw_row_norm + 1e-12)
            )
            tl.store(metrics_ptr + row_slot * 2, health)
            tl.store(metrics_ptr + row_slot * 2 + 1, logic_gain)


def triton_ready(w: torch.Tensor) -> bool:
    return (
        TRITON_AVAILABLE
        and w.is_cuda
        and w.ndim == 2
        and w.dtype in (torch.float16, torch.bfloat16, torch.float32)
    )


def launch_coolc_quant_step(
    w: torch.Tensor, g: torch.Tensor, active: torch.Tensor, row_lr_scales: torch.Tensor,
    m_q: torch.Tensor, v_q: torch.Tensor, m_scale: torch.Tensor, v_scale: torch.Tensor,
    lr: float, beta1: float, beta2: float, eps: float, weight_decay: float,
    bias1: float, bias2_sqrt: float,
    protect_orthogonal: bool = True,
) -> tuple[float, float]:
    n_active = active.numel()
    n_cols = w.shape[1]
    grid = (n_active, (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE)
    metrics = torch.empty((n_active, 2), device=w.device, dtype=torch.float32)
    _coolc_quant_step_kernel[grid](
        w, g, active, row_lr_scales, m_q, v_q, m_scale, v_scale, metrics,
        n_cols, w.stride(0), g.stride(0), m_q.stride(0), m_scale.stride(0),
        float(lr), float(beta1), float(beta2), float(eps), float(weight_decay),
        float(bias1), float(bias2_sqrt),
        protect_orthogonal=protect_orthogonal,
        BLOCK_SIZE=BLOCK_SIZE,
    )
    if n_active == 0:
        return 100.0, 0.0
    means = metrics.mean(dim=0)
    return float(means[0].item() * 100.0), float(means[1].item())
