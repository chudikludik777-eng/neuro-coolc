"""Three-phase sparse optimizer for sequential domain adaptation."""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
from torch import Tensor
from torch.optim import Optimizer
from torch.nn import functional as F

from . import cuda_backend
from .triton_kernel import BLOCK_SIZE, launch_coolc_quant_step, triton_ready


def _projected_adam_update(
    gradients: Tensor,
    old_m: Tensor,
    old_v: Tensor,
    protected: Tensor,
    beta1: float,
    beta2: float,
    bias1: float,
    bias2_sqrt: float,
    eps: float,
    protect_orthogonal: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    raw_norm = gradients.square().sum(dim=1)
    if protect_orthogonal:
        dot = (gradients * old_m).sum(dim=1)
        old_norm = old_m.square().sum(dim=1)
        conflict = protected & (dot < 0.0)
        coefficient = torch.where(
            conflict, dot / (old_norm + 1.0e-6), torch.zeros_like(dot)
        )
        clean_gradients = gradients - coefficient.unsqueeze(1) * old_m
        health = (~conflict).float().mean()
        logic_gain = (
            1.0
            - clean_gradients.square().sum(dim=1) / (raw_norm + 1.0e-12)
        ).clamp_min(0.0).mean()
    else:
        clean_gradients = gradients
        health = torch.ones((), device=gradients.device)
        logic_gain = torch.zeros((), device=gradients.device)

    m = beta1 * old_m + (1.0 - beta1) * clean_gradients
    v = beta2 * old_v + (1.0 - beta2) * clean_gradients.square()
    update = (m / bias1) / (
        v.clamp_min(0.0).sqrt() / bias2_sqrt + eps
    )
    return m, v, update, health, logic_gain


class NeuroCoolC(Optimizer):
    """Sparse Adam with fast acquisition, capped myelin protection and sleep.

    Matrix parameters use active-row routing and blockwise quantized moments.
    During the first ``hippocampus_steps`` of each task, scout rows receive a
    larger learning-rate multiplier while every individual parameter update is
    bounded by ``max_step_norm``. Myelin tracks important rows; at most 60% of
    rows are protected at once, leaving a plastic subspace for later tasks.
    Every ``sleep_every`` steps, small accumulated update components are softly
    consolidated rather than removed.
    """

    version = "2.1.0"

    def __init__(
        self,
        params: Iterable,
        lr: float | str = "auto",
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-6,
        weight_decay: float = 0.01,
        active_ratio: float = 0.25,
        route_every: int = 4,
        hippocampus_steps: int = 15,
        hippocampus_boost: float = 2.5,
        max_step_norm: float = 0.01,
        core_lr_scale: float = 0.20,
        protect_memory: bool = True,
        protect_orthogonal: bool = True,
        sleep_every: int = 25,
        quantize_moments: bool = True,
        orthogonal_plasticity: bool = True,
        ortho_steps: int = 3,
    ) -> None:
        if not 0.05 <= active_ratio <= 1.0:
            raise ValueError("active_ratio must be in [0.05, 1.0]")
        if lr != "auto" and (
            isinstance(lr, bool)
            or not isinstance(lr, (int, float))
            or not math.isfinite(float(lr))
            or lr <= 0
        ):
            raise ValueError("lr must be 'auto' or a finite positive number")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if not 0.0 <= core_lr_scale <= 1.0:
            raise ValueError("core_lr_scale must be in [0, 1]")
        if route_every < 1 or sleep_every < 1 or hippocampus_steps < 0:
            raise ValueError("route_every/sleep_every must be positive and hippocampus_steps non-negative")
        if hippocampus_boost < 1 or max_step_norm <= 0:
            raise ValueError("hippocampus_boost must be >= 1 and max_step_norm positive")
        if ortho_steps < 1:
            raise ValueError("ortho_steps must be a positive integer")
        auto_lr = lr == "auto"
        defaults = dict(
            lr=3e-3 if auto_lr else float(lr),
            auto_lr=auto_lr,
            betas=betas,
            eps=float(eps),
            weight_decay=float(weight_decay),
            active_ratio=float(active_ratio),
            route_every=int(route_every),
            hippocampus_steps=int(hippocampus_steps),
            hippocampus_boost=float(hippocampus_boost),
            max_step_norm=float(max_step_norm),
            core_lr_scale=float(core_lr_scale),
            protect_memory=bool(protect_memory),
            protect_orthogonal=bool(protect_orthogonal),
            sleep_every=int(sleep_every),
            quantize_moments=bool(quantize_moments),
            orthogonal_plasticity=bool(orthogonal_plasticity),
            ortho_steps=int(ortho_steps),
        )
        super().__init__(params, defaults)
        self.step_count = 0
        self.task_step_count = 0
        self.memory_health = 100.0
        self.myelin_coverage = 0.0
        self.sleep_cycles = 0
        self.active_params_pct = 0.0

    def begin_new_task(self) -> None:
        """Start the hippocampus acquisition window while retaining myelin."""
        self.task_step_count = 0
        for state in self.state.values():
            state.pop("mask_cache", None)

    @torch.no_grad()
    def step(self, closure=None) -> Optional[Tensor]:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.step_count += 1
        self.task_step_count += 1
        active_numel = 0
        total_numel = 0
        for group in self.param_groups:
            for parameter in group["params"]:
                if parameter.grad is not None:
                    self._step_parameter(parameter, group)
                    total_numel += parameter.numel()
                    if parameter.ndim == 2 and parameter.shape[0] >= 16:
                        active = self.state[parameter].get("mask_cache", {}).get(
                            "active"
                        )
                        if active is not None:
                            active_numel += active.numel() * parameter.shape[1]
                    else:
                        active_numel += parameter.numel()
        self.active_params_pct = (
            100.0 * active_numel / total_numel if total_numel else 0.0
        )
        if any(self.task_step_count % group["sleep_every"] == 0 for group in self.param_groups):
            self._sleep_consolidate()
        return loss

    def get_diagnostics(self) -> dict[str, float | int]:
        """Return a snapshot of optimizer health and sparse update coverage."""
        return {
            "memory_health": float(self.memory_health),
            "myelin_coverage": float(self.myelin_coverage),
            "sleep_cycles": int(self.sleep_cycles),
            "active_params_pct": float(self.active_params_pct),
        }

    def _step_parameter(self, parameter: Tensor, group: dict) -> None:
        update_group = group
        if group["auto_lr"]:
            state = self.state[parameter]
            gradient = parameter.grad.detach()
            gradient_norm = float(
                torch.linalg.vector_norm(gradient, dtype=torch.float32).item()
            )
            if not math.isfinite(gradient_norm):
                gradient_norm = 0.0
            previous_norm = state.get("gradient_norm_ema", gradient_norm)
            damping = min(
                1.0,
                max(0.1, (2.0 * previous_norm) / max(gradient_norm, 1.0e-12)),
            )
            state["gradient_norm_ema"] = (
                0.9 * previous_norm + 0.1 * gradient_norm
            )
            warmup_scale = min(1.0, self.step_count / 10.0)
            in_features = (
                parameter.shape[1] if parameter.ndim == 2 else 1
            )
            layer_scale = 1.0 / math.sqrt(max(1, in_features))
            update_group = group.copy()
            update_group["lr"] = (
                group["lr"] * layer_scale * warmup_scale * damping
            )
        if parameter.ndim != 2 or parameter.shape[0] < 16:
            self._dense_step(parameter, update_group)
        else:
            self._sparse_step(parameter, update_group)

    def _dense_step(self, parameter: Tensor, group: dict) -> None:
        state = self.state[parameter]
        step = state.get("step", 0) + 1
        state["step"] = step
        gradient = torch.nan_to_num(
            parameter.grad.detach().float(), nan=0.0, posinf=1.0, neginf=-1.0
        ).clamp_(-1.0, 1.0)
        if group["orthogonal_plasticity"] and parameter.ndim == 2:
            gradient = self._orthogonalize_gradient(
                gradient, group["ortho_steps"]
            )
        m = state.setdefault("m", torch.zeros_like(gradient))
        v = state.setdefault("v", torch.zeros_like(gradient))
        beta1, beta2 = group["betas"]
        m.mul_(beta1).add_(gradient, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
        update = (m / (1.0 - beta1**step)) / (
            v.sqrt() / math.sqrt(1.0 - beta2**step) + group["eps"]
        )
        learning_rate = group["lr"]
        parameter.mul_(1.0 - learning_rate * group["weight_decay"])
        parameter.add_(update.to(parameter.dtype), alpha=-learning_rate)

    def _sparse_step(self, parameter: Tensor, group: dict) -> None:
        state = self.state[parameter]
        step = state.get("step", 0) + 1
        state["step"] = step
        n_rows, n_cols = parameter.shape
        gradient = parameter.grad.detach()
        row_grad_norms = torch.linalg.vector_norm(
            gradient, dim=1, dtype=torch.float32
        )
        row_grad_norms = torch.nan_to_num(
            row_grad_norms, nan=0.0, posinf=0.0, neginf=0.0
        )

        myelin = state.setdefault(
            "myelin", torch.zeros(n_rows, device=parameter.device, dtype=torch.float32)
        )
        myelin.mul_(0.992)
        torch.maximum(myelin, row_grad_norms, out=myelin)
        cache = state.get("mask_cache")
        refresh_mask = (
            cache is None
            or step % group["route_every"] == 1 % group["route_every"]
        )
        if refresh_mask:
            k = max(1, min(n_rows, int(round(n_rows * group["active_ratio"]))))
            k_top = max(1, int(k * 0.85))
            k_scout = k - k_top
            top = torch.topk(
                row_grad_norms, k_top, largest=True, sorted=False
            ).indices
            if k_scout:
                candidate_mask = torch.ones(
                    n_rows, device=parameter.device, dtype=torch.bool
                )
                candidate_mask[top] = False
                remaining = torch.arange(n_rows, device=parameter.device)[
                    candidate_mask
                ]
                generator = None
                if torch.distributed.is_available() and torch.distributed.is_initialized():
                    generator = torch.Generator(device=parameter.device)
                    generator.manual_seed(self.step_count)
                scout = remaining[
                    torch.randperm(
                        remaining.numel(),
                        generator=generator,
                        device=parameter.device,
                    )[:k_scout]
                ]
                active = torch.cat((top, scout))
            else:
                scout = torch.empty(0, device=parameter.device, dtype=torch.long)
                active = top
            protect_count = min(
                int(n_rows * 0.60), int((myelin > 0).sum().item())
            )
            protected_rows = torch.zeros(
                n_rows, device=parameter.device, dtype=torch.bool
            )
            if group["protect_memory"] and protect_count:
                threshold = torch.quantile(myelin, 0.40)
                candidates = torch.nonzero(
                    myelin > threshold, as_tuple=False
                ).flatten()
                if candidates.numel() > protect_count:
                    candidate_scores = myelin.index_select(0, candidates)
                    candidates = candidates[
                        torch.topk(
                            candidate_scores, protect_count, sorted=False
                        ).indices
                    ]
                protected_rows[candidates] = True
            is_protected = protected_rows.index_select(0, active)
            scout_mask = (
                torch.isin(active, scout)
                if scout.numel()
                else torch.zeros_like(is_protected)
            )
            cached_lr_scales = torch.where(
                is_protected,
                torch.full_like(is_protected, group["core_lr_scale"], dtype=torch.float32),
                torch.ones_like(is_protected, dtype=torch.float32),
            )
            cache = {
                "step": step,
                "active": active,
                "scout_mask": scout_mask,
                "protected": is_protected,
                "lr_scales": cached_lr_scales,
            }
            state["mask_cache"] = cache
            self.myelin_coverage = (
                float(protected_rows.float().mean().item() * 100.0)
                if group["protect_memory"] and n_rows
                else 0.0
            )
        active = cache["active"]
        scout_mask = cache["scout_mask"]
        is_protected = cache["protected"]
        row_lr_scales = cache["lr_scales"]
        if self.task_step_count <= group["hippocampus_steps"]:
            row_lr_scales = row_lr_scales * torch.where(
                scout_mask,
                torch.full_like(row_lr_scales, group["hippocampus_boost"]),
                torch.ones_like(row_lr_scales),
            )

        if group["orthogonal_plasticity"]:
            self._orthogonalize_plastic_rows(
                gradient, active, is_protected, group["ortho_steps"]
            )

        beta1, beta2 = group["betas"]
        bias1 = 1.0 - beta1**step
        bias2_sqrt = math.sqrt(1.0 - beta2**step)
        before_active = parameter.index_select(0, active).float().clone()
        if group["quantize_moments"]:
            m_q, v_q, m_scale, v_scale = self._ensure_quantized_state(
                state, parameter, n_rows, n_cols
            )
            native_ready = (
                parameter.is_contiguous()
                and gradient.is_contiguous()
                and gradient.dtype == parameter.dtype
                and cuda_backend.cuda_ext_ready(parameter)
            )
            if native_ready:
                self.memory_health, _ = cuda_backend.launch_coolc_quant_step_cuda(
                    parameter,
                    gradient,
                    active,
                    row_lr_scales,
                    m_q,
                    v_q,
                    m_scale,
                    v_scale,
                    group["lr"],
                    beta1,
                    beta2,
                    group["eps"],
                    group["weight_decay"],
                    bias1,
                    bias2_sqrt,
                    group["protect_orthogonal"],
                )
                self._finalize_active_step(
                    parameter, active, before_active, state, group
                )
                return
            if (
                parameter.is_contiguous()
                and gradient.is_contiguous()
                and gradient.dtype == parameter.dtype
                and triton_ready(parameter)
            ):
                self.memory_health, _ = launch_coolc_quant_step(
                    parameter,
                    gradient,
                    active,
                    row_lr_scales,
                    m_q,
                    v_q,
                    m_scale,
                    v_scale,
                    group["lr"],
                    beta1,
                    beta2,
                    group["eps"],
                    group["weight_decay"],
                    bias1,
                    bias2_sqrt,
                    protect_orthogonal=group["protect_orthogonal"],
                )
                self._finalize_active_step(
                    parameter, active, before_active, state, group
                )
                return
            self._pytorch_quantized_step(
                parameter,
                gradient,
                active,
                row_lr_scales,
                is_protected,
                state,
                group,
                beta1,
                beta2,
                bias1,
                bias2_sqrt,
            )
        else:
            self._pytorch_fp32_step(
                parameter,
                gradient,
                active,
                row_lr_scales,
                is_protected,
                state,
                group,
                beta1,
                beta2,
                bias1,
                bias2_sqrt,
            )
        self._finalize_active_step(
            parameter, active, before_active, state, group
        )

    @staticmethod
    def _orthogonalize_gradient(gradient: Tensor, steps: int) -> Tensor:
        normalized = gradient / torch.linalg.vector_norm(gradient).clamp_min(1e-12)
        for _ in range(steps):
            gram = normalized @ normalized.transpose(0, 1)
            normalized = 1.5 * normalized - 0.5 * (gram @ normalized)
        return normalized

    @classmethod
    def _orthogonalize_plastic_rows(
        cls,
        gradient: Tensor,
        active: Tensor,
        protected: Tensor,
        steps: int,
    ) -> None:
        plastic_slots = torch.nonzero(~protected, as_tuple=False).flatten()
        if not plastic_slots.numel():
            return
        active_gradient = torch.nan_to_num(
            gradient.index_select(0, active).float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp_(-1.0, 1.0)
        plastic_gradient = active_gradient.index_select(0, plastic_slots)
        if not bool(torch.isfinite(plastic_gradient).all()):
            raise FloatingPointError(
                "Plastic orthogonalization input contains non-finite gradients"
            )
        plastic_gradient = cls._orthogonalize_gradient(plastic_gradient, steps)
        active_gradient.index_copy_(0, plastic_slots, plastic_gradient)
        gradient.index_copy_(0, active, active_gradient.to(gradient.dtype))

    @staticmethod
    def _ensure_quantized_state(
        state: dict, parameter: Tensor, n_rows: int, n_cols: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        n_blocks = (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
        m_q = state.setdefault(
            "m_q",
            torch.zeros((n_rows, n_cols), device=parameter.device, dtype=torch.int8),
        )
        v_q = state.setdefault(
            "v_q",
            torch.zeros((n_rows, n_cols), device=parameter.device, dtype=torch.uint8),
        )
        m_scale = state.setdefault(
            "m_scale",
            torch.full(
                (n_rows, n_blocks),
                1.0e-12,
                device=parameter.device,
                dtype=torch.float16,
            ),
        )
        v_scale = state.setdefault(
            "v_scale",
            torch.full(
                (n_rows, n_blocks),
                1.0e-12,
                device=parameter.device,
                dtype=torch.float16,
            ),
        )
        return m_q, v_q, m_scale, v_scale

    @staticmethod
    def _dequantize_active(
        state: dict, active: Tensor, n_cols: int
    ) -> tuple[Tensor, Tensor]:
        n_blocks = (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
        padded_cols = n_blocks * BLOCK_SIZE
        m_q = F.pad(
            state["m_q"].index_select(0, active), (0, padded_cols - n_cols)
        )
        v_q = F.pad(
            state["v_q"].index_select(0, active), (0, padded_cols - n_cols)
        )
        scales_m = state["m_scale"].index_select(0, active).float()
        scales_v = state["v_scale"].index_select(0, active).float()
        m = m_q.float().reshape(-1, n_blocks, BLOCK_SIZE)
        v = v_q.float().reshape(-1, n_blocks, BLOCK_SIZE)
        m.mul_(scales_m.unsqueeze(-1) / 127.0)
        v.mul_(scales_v.unsqueeze(-1) / 255.0)
        return (
            m.reshape(active.numel(), padded_cols)[:, :n_cols],
            v.reshape(active.numel(), padded_cols)[:, :n_cols],
        )

    @staticmethod
    def _requantize_active(
        state: dict, active: Tensor, m: Tensor, v: Tensor, n_cols: int
    ) -> None:
        n_blocks = (n_cols + BLOCK_SIZE - 1) // BLOCK_SIZE
        padded_cols = n_blocks * BLOCK_SIZE
        m_blocks = F.pad(m.float(), (0, padded_cols - n_cols)).reshape(
            active.numel(), n_blocks, BLOCK_SIZE
        )
        v_blocks = F.pad(v.float(), (0, padded_cols - n_cols)).reshape(
            active.numel(), n_blocks, BLOCK_SIZE
        )
        m_scale = m_blocks.abs().amax(dim=2).clamp_min(1e-12)
        v_scale = v_blocks.clamp_min(0).amax(dim=2).clamp_min(1e-12)
        m_q = torch.round(m_blocks / m_scale.unsqueeze(-1) * 127).clamp(
            -127, 127
        ).to(torch.int8)
        v_q = torch.round(
            v_blocks.clamp_min(0) / v_scale.unsqueeze(-1) * 255
        ).clamp(0, 255).to(torch.uint8)
        state["m_q"].index_copy_(
            0, active, m_q.reshape(active.numel(), padded_cols)[:, :n_cols]
        )
        state["v_q"].index_copy_(
            0, active, v_q.reshape(active.numel(), padded_cols)[:, :n_cols]
        )
        state["m_scale"].index_copy_(0, active, m_scale.to(torch.float16))
        state["v_scale"].index_copy_(0, active, v_scale.to(torch.float16))

    def _pytorch_quantized_step(
        self,
        parameter: Tensor,
        gradient: Tensor,
        active: Tensor,
        row_lr_scales: Tensor,
        protected: Tensor,
        state: dict,
        group: dict,
        beta1: float,
        beta2: float,
        bias1: float,
        bias2_sqrt: float,
    ) -> None:
        m, v = self._dequantize_active(state, active, parameter.shape[1])
        active_gradients = torch.nan_to_num(
            gradient.index_select(0, active).float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp_(-1.0, 1.0)
        m, v, update, health, _ = _projected_adam_update(
            active_gradients,
            m,
            v,
            protected,
            beta1,
            beta2,
            bias1,
            bias2_sqrt,
            group["eps"],
            group["protect_orthogonal"],
        )
        self.memory_health = float(health.item() * 100.0)
        before = parameter.index_select(0, active).float()
        row_lr = group["lr"] * row_lr_scales.unsqueeze(1)
        updated = before * (1.0 - row_lr * group["weight_decay"])
        updated.add_(update * row_lr, alpha=-1.0)
        if self.task_step_count <= group["hippocampus_steps"]:
            delta = (updated - before).clamp(
                -group["max_step_norm"], group["max_step_norm"]
            )
            updated = before + delta
        parameter.index_copy_(0, active, updated.to(parameter.dtype))
        self._requantize_active(state, active, m, v, parameter.shape[1])

    def _pytorch_fp32_step(
        self,
        parameter: Tensor,
        gradient: Tensor,
        active: Tensor,
        row_lr_scales: Tensor,
        protected: Tensor,
        state: dict,
        group: dict,
        beta1: float,
        beta2: float,
        bias1: float,
        bias2_sqrt: float,
    ) -> None:
        n_rows, n_cols = parameter.shape
        m_all = state.setdefault(
            "m_fp32",
            torch.zeros((n_rows, n_cols), device=parameter.device, dtype=torch.float32),
        )
        v_all = state.setdefault(
            "v_fp32",
            torch.zeros((n_rows, n_cols), device=parameter.device, dtype=torch.float32),
        )
        m = m_all.index_select(0, active)
        v = v_all.index_select(0, active)
        active_gradients = torch.nan_to_num(
            gradient.index_select(0, active).float(),
            nan=0.0,
            posinf=1.0,
            neginf=-1.0,
        ).clamp_(-1.0, 1.0)
        dot = (active_gradients * m).sum(dim=1)
        conflict = protected & (dot < 0) & group["protect_orthogonal"]
        old_norm = m.square().sum(dim=1)
        coefficient = torch.where(
            conflict, dot / (old_norm + 1e-6), torch.zeros_like(dot)
        )
        clean = active_gradients - coefficient.unsqueeze(1) * m
        self.memory_health = float((~conflict).float().mean().item() * 100.0)
        m.mul_(beta1).add_(clean, alpha=1.0 - beta1)
        v.mul_(beta2).addcmul_(clean, clean, value=1.0 - beta2)
        m_all.index_copy_(0, active, m)
        v_all.index_copy_(0, active, v)
        update = (m / bias1) / (
            v.clamp_min(0).sqrt() / bias2_sqrt + group["eps"]
        )
        before = parameter.index_select(0, active).float()
        row_lr = group["lr"] * row_lr_scales.unsqueeze(1)
        updated = before * (1.0 - row_lr * group["weight_decay"])
        updated.add_(update * row_lr, alpha=-1.0)
        if self.task_step_count <= group["hippocampus_steps"]:
            updated = before + (updated - before).clamp(
                -group["max_step_norm"], group["max_step_norm"]
            )
        parameter.index_copy_(0, active, updated.to(parameter.dtype))

    def _finalize_active_step(
        self,
        parameter: Tensor,
        active: Tensor,
        before: Tensor,
        state: dict,
        group: dict,
    ) -> None:
        if self.task_step_count <= group["hippocampus_steps"]:
            after = parameter.index_select(0, active).float()
            bounded = before + (after - before).clamp(
                -group["max_step_norm"], group["max_step_norm"]
            )
            parameter.index_copy_(0, active, bounded.to(parameter.dtype))
        delta = parameter.index_select(0, active).float() - before
        state.setdefault("sleep_rows", []).append(active.detach().clone())
        state.setdefault("sleep_deltas", []).append(delta.detach())

    def _sleep_consolidate(self) -> None:
        for parameter, state in self.state.items():
            row_batches = state.pop("sleep_rows", None)
            delta_batches = state.pop("sleep_deltas", None)
            if not row_batches or not delta_batches:
                continue
            rows = torch.cat(row_batches)
            deltas = torch.cat(delta_batches)
            unique_rows, inverse = torch.unique(
                rows, sorted=False, return_inverse=True
            )
            accumulated = torch.zeros(
                (unique_rows.numel(), parameter.shape[1]),
                device=parameter.device,
                dtype=deltas.dtype,
            )
            accumulated.index_add_(0, inverse, deltas)
            threshold = torch.quantile(
                accumulated.abs(), 0.50, dim=1, keepdim=True
            )
            weak_delta = torch.where(
                accumulated.abs() < threshold,
                accumulated * 0.5,
                torch.zeros_like(accumulated),
            )
            parameter.index_add_(
                0, unique_rows, -weak_delta.to(parameter.dtype)
            )
        self.sleep_cycles += 1


__all__ = ["NeuroCoolC"]
