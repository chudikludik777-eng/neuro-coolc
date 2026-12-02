from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from neuro_coolc import NeuroCoolC, NeuroTrainer
from neuro_coolc.sparse_4bit import (
    Sparse4BitLinear,
    inject_sparse4bit_adapters,
)


class TinyTokenizer:
    eos_token_id = 2
    pad_token_id = 0
    eos_token = "<eos>"
    pad_token = "<pad>"

    def __call__(self, texts, return_tensors=None, **kwargs):
        if isinstance(texts, str):
            ids = [[1, 3, 4, 5]]
            if return_tensors == "pt":
                return {
                    "input_ids": torch.tensor(ids),
                    "attention_mask": torch.ones_like(torch.tensor(ids)),
                }
            return {"input_ids": ids[0]}
        return {"input_ids": [[1, 3, 4, 5] for _ in texts]}

    def decode(self, tokens, skip_special_tokens=True):
        return "tiny answer"

    def save_pretrained(self, output_dir):
        return output_dir


class TinyCausalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 32)
        self.projection = nn.Linear(32, 16)
        self.generate_calls = []

    def forward(self, input_ids, labels):
        logits = self.projection(self.embedding(input_ids))
        loss = F.cross_entropy(
            logits[:, :-1].reshape(-1, logits.shape[-1]),
            labels[:, 1:].reshape(-1),
        )
        return SimpleNamespace(loss=loss)

    def generate(self, **kwargs):
        self.generate_calls.append(kwargs)
        token = torch.tensor([[6]], device=kwargs["input_ids"].device)
        return torch.cat((kwargs["input_ids"], token), dim=1)

    def save_pretrained(self, output_dir):
        torch.save(self.state_dict(), f"{output_dir}/tiny_model.pt")


def _trainer(model=None):
    return NeuroTrainer(
        model or TinyCausalModel(),
        tokenizer=TinyTokenizer(),
        mode="8gb",
        lr="auto",
        max_length=8,
    )


def test_sequential_training_uses_auto_lr_and_orthogonal_plasticity(capsys):
    trainer = _trainer()
    assert trainer.optimizer.param_groups[0]["auto_lr"] is True
    assert trainer.optimizer.param_groups[0]["orthogonal_plasticity"] is True

    trainer.train(
        [{"question": "first task", "answer": "answer"}],
        steps=2,
        batch_size=1,
        task_name="task_a",
    )
    assert trainer.optimizer.step_count == 2
    assert trainer.optimizer.task_step_count == 2

    trainer.train(
        [{"question": "second task", "answer": "answer"}],
        steps=1,
        batch_size=1,
        task_name="task_b",
    )
    assert trainer.optimizer.step_count == 3
    assert trainer.optimizer.task_step_count == 1
    assert "task_a" not in capsys.readouterr().out


def test_orthogonal_plasticity_configuration():
    parameter = nn.Parameter(torch.ones(4, 4))
    optimizer = NeuroCoolC(
        [parameter], orthogonal_plasticity=True, ortho_steps=2
    )
    group = optimizer.param_groups[0]
    assert group["orthogonal_plasticity"] is True
    assert group["ortho_steps"] == 2


def test_optimizer_myelin_state_restores_from_saved_model(tmp_path, monkeypatch):
    trainer = _trainer()
    trainer.train(
        [{"question": "retain this", "answer": "memory"}],
        steps=2,
        batch_size=1,
        task_name="task_a",
    )
    trainer.save_pretrained(tmp_path)
    checkpoint = torch.load(
        tmp_path / "optimizer_state.pt",
        map_location="cpu",
        weights_only=True,
    )
    assert checkpoint["step_count"] == trainer.optimizer.step_count
    assert checkpoint["task_step_count"] == trainer.optimizer.task_step_count

    class AutoModelForCausalLM:
        @staticmethod
        def from_pretrained(model_dir, **kwargs):
            model = TinyCausalModel()
            state = torch.load(
                f"{model_dir}/tiny_model.pt",
                map_location="cpu",
                weights_only=True,
            )
            model.load_state_dict(state)
            return model

    class AutoTokenizer:
        @staticmethod
        def from_pretrained(model_dir):
            return TinyTokenizer()

    transformers = ModuleType("transformers")
    transformers.AutoModelForCausalLM = AutoModelForCausalLM
    transformers.AutoTokenizer = AutoTokenizer
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    resumed = NeuroTrainer(str(tmp_path), mode="8gb", max_length=8)
    assert resumed.optimizer.step_count == trainer.optimizer.step_count
    assert resumed.optimizer.task_step_count == trainer.optimizer.task_step_count
    assert resumed.optimizer.get_diagnostics() == trainer.optimizer.get_diagnostics()

    saved_optimizer = checkpoint["optimizer_state_dict"]
    saved_parameters = saved_optimizer["param_groups"][0]["params"]
    restored_myelin_states = 0
    for parameter, parameter_id in zip(
        resumed.optimizer.param_groups[0]["params"], saved_parameters
    ):
        saved_state = saved_optimizer["state"].get(parameter_id, {})
        if "myelin" not in saved_state:
            continue
        restored_myelin = resumed.optimizer.state[parameter]["myelin"]
        assert torch.equal(restored_myelin.cpu(), saved_state["myelin"])
        restored_myelin_states += 1
    assert restored_myelin_states > 0


def test_ask_is_deterministic_by_default_and_diagnostics_schema():
    trainer = _trainer()
    first = trainer.ask("answer this", task_name="exam")
    second = trainer.ask("answer this", task_name="exam")

    assert first == second == "tiny answer"
    assert all(call["do_sample"] is False for call in trainer.model.generate_calls)
    assert set(trainer.optimizer.get_diagnostics()) == {
        "memory_health",
        "myelin_coverage",
        "sleep_cycles",
        "active_params_pct",
    }


def test_top_blocks_all_wraps_every_discovered_block():
    class Linear4bit(nn.Linear):
        pass

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = Linear4bit(8, 8)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Block() for _ in range(5)])

    model = Model()
    adapters = inject_sparse4bit_adapters(model, top_blocks="all")
    assert len(adapters) == 5
    assert sum(isinstance(layer, Sparse4BitLinear) for layer in model.modules()) == 5


@pytest.mark.parametrize("top_blocks", [0, -1, "last"])
def test_top_blocks_rejects_invalid_values(top_blocks):
    class Linear4bit(nn.Linear):
        pass

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.projection = Linear4bit(8, 8)

    model = nn.Module()
    model.layers = nn.ModuleList([Block()])
    with pytest.raises(ValueError, match="positive integer or 'all'"):
        inject_sparse4bit_adapters(model, top_blocks=top_blocks)
