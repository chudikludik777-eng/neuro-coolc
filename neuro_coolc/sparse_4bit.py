"""Full-rank sparse-delta wrappers for frozen bitsandbytes 4-bit layers."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class Sparse4BitLinear(nn.Module):
    """Keep a frozen NF4 linear layer and learn a full-rank sparse row delta."""

    def __init__(
        self,
        base_layer: nn.Module,
        *,
        dtype: torch.dtype = torch.float16,
        delta_row_ratio: float = 0.25,
    ) -> None:
        super().__init__()
        if not hasattr(base_layer, "in_features") or not hasattr(
            base_layer, "out_features"
        ):
            raise TypeError("base_layer must expose in_features and out_features")
        self.base_layer = base_layer
        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        if not 0.0 < delta_row_ratio <= 1.0:
            raise ValueError("delta_row_ratio must be in (0, 1]")
        for parameter in self.base_layer.parameters():
            parameter.requires_grad_(False)
        base_weight = getattr(base_layer, "weight", None)
        device = (
            base_weight.device
            if isinstance(base_weight, Tensor)
            else next(base_layer.parameters()).device
        )
        n_delta_rows = max(1, int(round(self.out_features * delta_row_ratio)))
        row_indices = torch.linspace(
            0, self.out_features - 1, steps=n_delta_rows, device=device
        ).round().to(torch.long)
        self.register_buffer("row_indices", row_indices, persistent=True)
        self.delta_weight = nn.Parameter(
            torch.zeros(
                (n_delta_rows, self.in_features), device=device, dtype=dtype
            )
        )

    def forward(self, inputs: Tensor) -> Tensor:
        base_output = self.base_layer(inputs)
        delta_output = F.linear(
            inputs.to(dtype=self.delta_weight.dtype),
            self.delta_weight,
        )
        expanded_indices = self.row_indices.view(
            *([1] * (delta_output.ndim - 1)), -1
        ).expand_as(delta_output)
        sparse_output = torch.zeros_like(base_output)
        sparse_output.scatter_add_(
            -1, expanded_indices, delta_output.to(base_output.dtype)
        )
        return base_output + sparse_output

    @torch.no_grad()
    def merge_and_unload(self) -> nn.Linear:
        """Return a dense linear layer with this delta merged into its base."""
        weight = self.base_layer.weight
        if hasattr(weight, "quant_state") and weight.quant_state is not None:
            try:
                import bitsandbytes.functional as bnb_functional
            except ImportError as exc:
                raise RuntimeError(
                    "bitsandbytes is required to dequantize this 4-bit base layer"
                ) from exc
            dense_weight = bnb_functional.dequantize_4bit(
                weight.data, quant_state=weight.quant_state
            )
        else:
            dense_weight = weight.detach()
        dense_weight = dense_weight.to(
            device=self.delta_weight.device, dtype=self.delta_weight.dtype
        ).clone()
        dense_weight.index_add_(
            0, self.row_indices, self.delta_weight
        )
        merged = nn.Linear(
            self.in_features,
            self.out_features,
            bias=getattr(self.base_layer, "bias", None) is not None,
            device=self.delta_weight.device,
            dtype=self.delta_weight.dtype,
        )
        merged.weight.copy_(dense_weight)
        base_bias = getattr(self.base_layer, "bias", None)
        if base_bias is not None:
            merged.bias.copy_(base_bias.detach().to(merged.bias))
        return merged

    def save_pretrained(self, output_dir: str | Path) -> None:
        """Save the trainable delta and its dimensions without copying the base."""
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "delta_weight": self.delta_weight.detach().cpu(),
                "row_indices": self.row_indices.detach().cpu(),
            },
            directory / "adapter.pt",
        )
        (directory / "adapter_config.json").write_text(
            json.dumps(
                {
                    "format": "neuro-coolc-sparse-4bit",
                    "in_features": self.in_features,
                    "out_features": self.out_features,
                    "delta_rows": int(self.row_indices.numel()),
                    "rank": "full",
                },
                indent=2,
            ),
            encoding="utf-8",
        )


def inject_sparse4bit_adapters(
    model: nn.Module,
    *,
    top_blocks: int | str = 4,
    delta_row_ratio: float = 0.25,
) -> list[Sparse4BitLinear]:
    """Discover transformer block lists and wrap their last quantized blocks.

    Discovery is based on module structure rather than architecture-specific
    attribute names such as ``model.layers``. Nested candidate lists are
    discarded after their containing block list has been selected.
    """
    if top_blocks != "all" and (
        isinstance(top_blocks, bool)
        or not isinstance(top_blocks, int)
        or top_blocks < 1
    ):
        raise ValueError("top_blocks must be a positive integer or 'all'")

    candidates = []
    for path, module in model.named_modules():
        if not isinstance(module, nn.ModuleList) or not len(module):
            continue
        blocks = [
            block
            for block in module
            if any(child.__class__.__name__ == "Linear4bit" for child in block.modules())
        ]
        if not blocks:
            continue
        subtree_ids = {
            id(child)
            for block in module
            for child in block.modules()
        }
        candidates.append(
            (len(blocks), path.count("."), path, module, blocks, subtree_ids)
        )
    if not candidates:
        raise ValueError(
            "Could not discover a ModuleList containing bitsandbytes Linear4bit transformer blocks"
        )

    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    selected_containers = []
    occupied_subtrees: set[int] = set()
    for candidate in candidates:
        _, _, _, _, _, subtree_ids = candidate
        if subtree_ids & occupied_subtrees:
            continue
        selected_containers.append(candidate)
        occupied_subtrees.update(subtree_ids)

    adapters: list[Sparse4BitLinear] = []
    wrapped_layers: set[int] = set()
    for _, _, _, _, blocks, _ in selected_containers:
        selected_blocks = blocks if top_blocks == "all" else blocks[-top_blocks:]
        for block in selected_blocks:
            for parent in list(block.modules()):
                for child_name, child in list(parent.named_children()):
                    if (
                        child.__class__.__name__ != "Linear4bit"
                        or id(child) in wrapped_layers
                    ):
                        continue
                    adapter = Sparse4BitLinear(
                        child, delta_row_ratio=delta_row_ratio
                    )
                    setattr(parent, child_name, adapter)
                    adapters.append(adapter)
                    wrapped_layers.add(id(child))
    if not adapters:
        raise RuntimeError(
            "No bitsandbytes Linear4bit layers were found in the selected transformer blocks"
        )
    return adapters


def merge_model_adapters(model: nn.Module) -> nn.Module:
    """Replace all sparse 4-bit wrappers with merged dense Linear layers."""
    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if isinstance(child, Sparse4BitLinear):
                setattr(parent, child_name, child.merge_and_unload())
    return model


__all__ = [
    "Sparse4BitLinear",
    "inject_sparse4bit_adapters",
    "merge_model_adapters",
]
