"""Dataset-aware training helper for NeuroCoolC."""

from __future__ import annotations

import csv
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from .optimizer import NeuroCoolC
from .sparse_4bit import (
    Sparse4BitLinear,
    inject_sparse4bit_adapters,
    merge_model_adapters,
)

_SUPPORTED_MODES = {"4gb", "8gb", "16gb"}


class NeuroTrainer:
    """Fine-tune a causal LM from a supported dataset using NeuroCoolC."""

    def __init__(
        self,
        model: str | torch.nn.Module,
        tokenizer=None,
        mode: str = "4gb",
        protect_memory: bool = True,
        max_length: int = 256,
        lr: float | str = "auto",
        top_blocks: int | str = 4,
    ) -> None:
        if mode not in _SUPPORTED_MODES:
            raise ValueError("mode must be '4gb', '8gb', or '16gb'")
        if max_length < 1:
            raise ValueError("max_length must be positive")
        if top_blocks != "all" and (
            isinstance(top_blocks, bool)
            or not isinstance(top_blocks, int)
            or top_blocks < 1
        ):
            raise ValueError("top_blocks must be a positive integer or 'all'")
        self.mode = mode
        self.max_length = max_length
        self.top_blocks = top_blocks
        self.last_train_tokens = 0
        self._completed_training_run = False
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = tokenizer
        local_model_dir = (
            Path(model) if isinstance(model, str) and Path(model).is_dir() else None
        )

        if isinstance(model, str):
            try:
                from transformers import AutoModelForCausalLM, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Loading a model by name requires the 'full' optional dependencies"
                ) from exc
            self.tokenizer = tokenizer or AutoTokenizer.from_pretrained(model)
            if self.tokenizer.pad_token_id is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            if mode == "4gb":
                from transformers import BitsAndBytesConfig

                config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model,
                    quantization_config=config,
                    device_map="auto",
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model,
                    torch_dtype=(
                        torch.float16
                        if self.device.type == "cuda"
                        else torch.float32
                    ),
                ).to(self.device)
        else:
            self.model = model
            is_quantized = bool(
                getattr(model, "is_loaded_in_4bit", False)
                or getattr(model, "is_loaded_in_8bit", False)
            )
            if not is_quantized:
                if mode in ("8gb", "16gb") and self.device.type == "cuda":
                    self.model.to(device=self.device, dtype=torch.float16)
                else:
                    self.model.to(self.device)
        if hasattr(self.model, "get_input_embeddings"):
            embeddings = self.model.get_input_embeddings()
            embedding_weight = getattr(embeddings, "weight", None)
            if embedding_weight is not None and embedding_weight.device.type != "meta":
                self.device = embedding_weight.device

        if hasattr(self.model, "gradient_checkpointing_enable"):
            self.model.gradient_checkpointing_enable()
            if hasattr(self.model, "enable_input_require_grads"):
                self.model.enable_input_require_grads()

        self.adapters: list[Sparse4BitLinear] = []
        if mode == "4gb":
            self.adapters = inject_sparse4bit_adapters(
                self.model, top_blocks=top_blocks
            )
            trainable = [adapter.delta_weight for adapter in self.adapters]
        else:
            for parameter in self.model.parameters():
                parameter.requires_grad_(True)
            trainable = [
                parameter
                for parameter in self.model.parameters()
                if parameter.requires_grad
            ]
        if not trainable:
            raise ValueError("No trainable parameters were found")

        self.optimizer = NeuroCoolC(
            trainable,
            lr=lr,
            active_ratio=0.25,
            protect_memory=protect_memory,
            protect_orthogonal=protect_memory,
            quantize_moments=True,
        )
        self._base_lrs = [group["lr"] for group in self.optimizer.param_groups]
        if local_model_dir is not None:
            optimizer_state_path = local_model_dir / "optimizer_state.pt"
            if optimizer_state_path.is_file():
                checkpoint = torch.load(
                    optimizer_state_path,
                    map_location="cpu",
                    weights_only=True,
                )
                required = {
                    "optimizer_state_dict",
                    "step_count",
                    "task_step_count",
                    "memory_health",
                    "myelin_coverage",
                    "sleep_cycles",
                    "active_params_pct",
                }
                if not isinstance(checkpoint, dict) or not required.issubset(
                    checkpoint
                ):
                    raise ValueError(
                        f"Invalid optimizer checkpoint: {optimizer_state_path}"
                    )
                self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                self.optimizer.step_count = int(checkpoint["step_count"])
                self.optimizer.task_step_count = int(checkpoint["task_step_count"])
                self.optimizer.memory_health = float(checkpoint["memory_health"])
                self.optimizer.myelin_coverage = float(
                    checkpoint["myelin_coverage"]
                )
                self.optimizer.sleep_cycles = int(checkpoint["sleep_cycles"])
                self.optimizer.active_params_pct = float(
                    checkpoint["active_params_pct"]
                )
                self._base_lrs = checkpoint.get(
                    "base_lrs", [group["lr"] for group in self.optimizer.param_groups]
                )
                self._completed_training_run = bool(
                    checkpoint.get("completed_training_run", False)
                )

    @classmethod
    def _format_record(cls, record: Any) -> str:
        if isinstance(record, str):
            text = record.strip()
            if text:
                return text
            raise ValueError("Text records must not be empty")
        if not isinstance(record, dict):
            raise TypeError("Each record must be a string or mapping")
        if isinstance(record.get("text"), str):
            return cls._format_record(record["text"])
        if "instruction" in record:
            parts = [f"### Instruction:\n{str(record['instruction']).strip()}"]
            user_input = str(record.get("input", "")).strip()
            response = str(record.get("output", "")).strip()
            if user_input:
                parts.append(f"### Input:\n{user_input}")
            if response:
                parts.append(f"### Response:\n{response}")
            return "\n\n".join(parts)
        if "question" in record and "answer" in record:
            return (
                f"### Question:\n{str(record['question']).strip()}\n\n"
                f"### Answer:\n{str(record['answer']).strip()}"
            )
        raise ValueError("Record needs text, instruction/output, or question/answer")

    @classmethod
    def _load_data(cls, data: Any) -> list[str]:
        if isinstance(data, (str, Path)):
            path = Path(data)
            if not path.is_file():
                supported = {".jsonl", ".json", ".csv", ".txt"}
                if path.suffix.lower() not in supported and isinstance(data, str):
                    return [cls._format_record(data)]
                raise FileNotFoundError(f"Dataset file not found: {path}")
            suffix = path.suffix.lower()
            if suffix == ".txt":
                records: Any = [
                    line
                    for line in path.read_text(encoding="utf-8").splitlines()
                    if line.strip()
                ]
            elif suffix == ".jsonl":
                with path.open(encoding="utf-8") as file:
                    records = [json.loads(line) for line in file if line.strip()]
            elif suffix == ".json":
                records = json.loads(path.read_text(encoding="utf-8"))
            elif suffix == ".csv":
                with path.open(encoding="utf-8-sig", newline="") as file:
                    records = list(csv.DictReader(file))
            else:
                raise ValueError("Supported file formats are JSONL, JSON, CSV, and TXT")
            if isinstance(records, dict):
                records = records.get("data", records)
                if isinstance(records, dict):
                    records = [records]
        else:
            records = data
        if hasattr(records, "column_names"):
            columns = records.column_names
            if not {"text", "instruction", "question"}.intersection(columns):
                raise ValueError("Dataset needs a text, instruction, or question column")
        try:
            iterator = iter(records)
        except TypeError as exc:
            raise TypeError(
                "data must be a supported file, Dataset, or iterable of records"
            ) from exc
        formatted = []
        for index, record in enumerate(iterator):
            try:
                formatted.append(cls._format_record(record))
            except (TypeError, ValueError) as exc:
                if isinstance(record, dict):
                    if "text" in record and (
                        not isinstance(record["text"], str)
                        or not record["text"].strip()
                    ):
                        schema_hint = "Field 'text' must be a non-empty string."
                    elif "question" in record and "answer" not in record:
                        schema_hint = "Missing required field: 'answer'."
                    elif "answer" in record and "question" not in record:
                        schema_hint = "Missing required field: 'question'."
                    elif "output" in record and "instruction" not in record:
                        schema_hint = "Missing required field: 'instruction'."
                    else:
                        schema_hint = (
                            "Missing required fields: provide 'text', both "
                            "'question' and 'answer', or 'instruction' "
                            "(with optional 'input' and 'output')."
                        )
                else:
                    schema_hint = (
                        "Expected a non-empty string or a mapping with text, "
                        "question/answer, or instruction fields."
                    )
                raise ValueError(
                    f"Invalid dataset record at index {index}: {exc}. "
                    f"{schema_hint}"
                ) from exc
        if not formatted:
            raise ValueError("Training dataset is empty")
        return formatted

    def _pack_sequences(self, texts: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Tokenize once on CPU, pack a stream, and retain true lengths for tail chunks."""
        encoded = self.tokenizer(
            texts,
            add_special_tokens=False,
            truncation=False,
            padding=False,
        )
        token_sequences = encoded["input_ids"]
        if isinstance(token_sequences, torch.Tensor):
            if token_sequences.ndim == 1:
                token_sequences = [token_sequences]
            elif token_sequences.ndim != 2:
                raise ValueError("Tokenizer input_ids must be a one- or two-dimensional batch")
        elif isinstance(token_sequences, list) and token_sequences and isinstance(
            token_sequences[0], int
        ):
            token_sequences = [token_sequences]
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
        non_empty_sequences = []
        for token_sequence in token_sequences:
            ids = torch.as_tensor(token_sequence, dtype=torch.long, device="cpu").reshape(-1)
            if ids.numel():
                non_empty_sequences.append(ids)
        if not non_empty_sequences:
            raise ValueError("Tokenization produced no non-empty sequences")
        if len(non_empty_sequences) > 1 and eos_token_id is None:
            raise ValueError(
                "The tokenizer must define eos_token_id to safely pack multiple samples"
            )

        parts = []
        for index, ids in enumerate(non_empty_sequences):
            parts.append(ids)
            if index + 1 < len(non_empty_sequences):
                parts.append(torch.tensor([eos_token_id], dtype=torch.long))
        token_stream = torch.cat(parts)
        chunks = []
        lengths = []
        for start in range(0, token_stream.numel(), self.max_length):
            chunk = token_stream[start : start + self.max_length]
            length = chunk.numel()
            if length < self.max_length:
                chunk = torch.nn.functional.pad(
                    chunk, (0, self.max_length - length), value=0
                )
            chunks.append(chunk)
            lengths.append(length)
        return torch.stack(chunks), torch.tensor(lengths, dtype=torch.long)

    @staticmethod
    def _with_task_name(texts: list[str], task_name: str | None) -> list[str]:
        if task_name is None:
            return texts
        if not isinstance(task_name, str) or not task_name.strip():
            raise ValueError("task_name must be a non-empty string when provided")
        prefix = f"[TASK: {task_name.strip()}]\n"
        return [prefix + text for text in texts]

    def train(
        self,
        data: Any,
        steps: int = 100,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 1,
        task_name: str | None = None,
    ) -> list[float]:
        if steps < 0 or batch_size < 1 or gradient_accumulation_steps < 1:
            raise ValueError("steps must be non-negative and batch sizes positive")
        if self.tokenizer is None:
            raise ValueError("A tokenizer is required for text training")
        texts = self._with_task_name(self._load_data(data), task_name)
        packed_ids, sequence_lengths = self._pack_sequences(texts)
        if not bool((sequence_lengths >= 2).any()):
            raise ValueError(
                "Training data contains fewer than two tokens after packing; "
                "provide longer text so causal-language-model loss can be computed."
            )
        full_length_indices = torch.nonzero(
            sequence_lengths == self.max_length, as_tuple=False
        ).flatten()
        if self._completed_training_run:
            self.optimizer.begin_new_task()
            self._completed_training_run = False
        self.model.train()
        losses: list[float] = []
        token_count = 0
        self.last_train_tokens = 0
        started = time.perf_counter()
        previous_loss: float | None = None
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        base_lrs = self._base_lrs
        for step in range(1, steps + 1):
            progress = (step - 1) / max(steps - 1, 1)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
            for group, base_lr in zip(self.optimizer.param_groups, base_lrs):
                group["lr"] = base_lr * scale
            self.optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(gradient_accumulation_steps):
                seed_index = int(torch.randint(0, packed_ids.shape[0], ()).item())
                sequence_length = int(sequence_lengths[seed_index].item())
                if sequence_length == self.max_length:
                    indices = full_length_indices[
                        torch.randint(0, full_length_indices.numel(), (batch_size,))
                    ]
                    microbatch_size = batch_size
                else:
                    indices = torch.tensor([seed_index], dtype=torch.long)
                    microbatch_size = 1
                batch = packed_ids.index_select(0, indices)[:, :sequence_length].to(
                    self.device
                )
                labels = batch.clone()
                token_count += batch.numel()
                try:
                    output = self.model(input_ids=batch, labels=labels)
                    loss = output.loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at step {step}")
                    (
                        loss
                        * microbatch_size
                        / batch_size
                        / gradient_accumulation_steps
                    ).backward()
                except torch.cuda.OutOfMemoryError as exc:
                    raise RuntimeError(
                        "CUDA ran out of memory during forward/backward. "
                        "Try mode='4gb', batch_size=1, or a smaller max_length."
                    ) from exc
                step_loss += float(loss.detach().item())
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            average_loss = step_loss / gradient_accumulation_steps
            losses.append(average_loss)
            if step % 10 == 0 or step == steps:
                elapsed = max(time.perf_counter() - started, 1e-9)
                speed = token_count / elapsed
                vram = (
                    torch.cuda.max_memory_allocated(self.device) / 1024**3
                    if self.device.type == "cuda"
                    else 0.0
                )
                trend = "↓" if previous_loss is None or average_loss <= previous_loss else "↑"
                health = max(0.0, min(100.0, self.optimizer.memory_health))
                marker = "✅" if health >= 80.0 else "⚠️"
                line = (
                    f"[Step {step}/{steps}] Loss: {average_loss:.3f} {trend} | "
                    f"Memory Health: {health:.1f}% {marker} | "
                    f"Myelin: {self.optimizer.myelin_coverage:.0f}% | "
                    f"Sleep: {self.optimizer.sleep_cycles} | "
                    f"VRAM: {vram:.2f} GB | {speed:.0f} tok/s"
                )
                try:
                    print(line)
                except UnicodeEncodeError:
                    print(
                        line.replace("↓", "down")
                        .replace("↑", "up")
                        .replace("✅", "OK")
                        .replace("⚠️", "WARN")
                    )
                previous_loss = average_loss
        self.last_train_tokens = token_count
        if steps > 0:
            self._completed_training_run = True
        return losses

    @torch.inference_mode()
    def evaluate_retention(
        self,
        eval_data: Any,
        prompt: str | None = None,
        *,
        batch_size: int = 1,
        max_new_tokens: int = 64,
        task_name: str | None = None,
    ) -> dict[str, Any]:
        """Measure packed validation loss and optionally generate a sample reply."""
        if self.tokenizer is None:
            raise RuntimeError(
                "Retention evaluation requires a tokenizer; pass tokenizer=... "
                "when creating NeuroTrainer."
            )
        if batch_size < 1 or max_new_tokens < 1:
            raise ValueError("batch_size and max_new_tokens must be positive")
        texts = self._with_task_name(self._load_data(eval_data), task_name)
        packed_ids, sequence_lengths = self._pack_sequences(texts)
        target_count = int((sequence_lengths - 1).clamp_min(0).sum().item())
        if target_count < 1:
            raise ValueError(
                "Validation data needs at least two tokens to calculate causal loss."
            )

        was_training = self.model.training
        self.model.eval()
        weighted_loss = 0.0
        try:
            for start in range(0, packed_ids.shape[0], batch_size):
                end = min(start + batch_size, packed_ids.shape[0])
                lengths = sequence_lengths[start:end]
                if bool((lengths != lengths[0]).any()):
                    chunk_indices = range(start, end)
                else:
                    chunk_indices = ()
                    length = int(lengths[0].item())
                    batch = packed_ids[start:end, :length].to(self.device)
                    output = self.model(input_ids=batch, labels=batch)
                    token_count = (length - 1) * (end - start)
                    weighted_loss += float(output.loss.item()) * token_count
                    continue
                for index in chunk_indices:
                    length = int(sequence_lengths[index].item())
                    if length < 2:
                        continue
                    batch = packed_ids[index : index + 1, :length].to(self.device)
                    output = self.model(input_ids=batch, labels=batch)
                    weighted_loss += float(output.loss.item()) * (length - 1)

            result: dict[str, Any] = {
                "loss": weighted_loss / target_count,
                "tokens": target_count,
            }
            if prompt is not None:
                if not hasattr(self.model, "generate"):
                    raise RuntimeError(
                        "This model does not support generate(); omit prompt or use "
                        "a causal language model."
                    )
                if not hasattr(self.tokenizer, "decode"):
                    raise RuntimeError(
                        "Sample generation requires tokenizer.decode(); omit prompt "
                        "or use a tokenizer with a decode method."
                    )
                encoded_prompt = self.tokenizer(
                    self._with_task_name([prompt], task_name)[0],
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.max_length,
                )
                input_ids = encoded_prompt["input_ids"].to(self.device)
                generated = self.model.generate(
                    input_ids=input_ids,
                    max_new_tokens=max_new_tokens,
                )
                continuation = generated[0, input_ids.shape[1] :]
                result["generated_text"] = self.tokenizer.decode(
                    continuation, skip_special_tokens=True
                )
            return result
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "CUDA ran out of memory during retention evaluation. "
                "Try mode='4gb', batch_size=1, or a smaller max_length."
            ) from exc
        finally:
            if was_training:
                self.model.train()

    @torch.inference_mode()
    def ask(
        self,
        prompt: str,
        task_name: str | None = None,
        max_new_tokens: int = 128,
        do_sample: bool = False,
    ) -> str:
        """Generate a response for a prompt, optionally tagged with a task name."""
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt must be a non-empty string")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if self.tokenizer is None or not hasattr(self.tokenizer, "decode"):
            raise RuntimeError(
                "Generation requires a tokenizer with both call() and decode() methods."
            )
        if not hasattr(self.model, "generate"):
            raise RuntimeError(
                "This model does not support generate(); use a causal language model."
            )
        tagged_prompt = self._with_task_name([prompt], task_name)[0]
        encoded = self.tokenizer(
            tagged_prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        )
        input_ids = encoded["input_ids"].to(self.device)
        model_inputs = {
            "input_ids": input_ids,
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            model_inputs["attention_mask"] = attention_mask.to(self.device)
        was_training = self.model.training
        self.model.eval()
        try:
            generated = self.model.generate(**model_inputs)
            continuation = generated[0, input_ids.shape[1] :]
            return self.tokenizer.decode(
                continuation, skip_special_tokens=True
            )
        except torch.cuda.OutOfMemoryError as exc:
            raise RuntimeError(
                "CUDA ran out of memory during generation. Try mode='4gb', "
                "a shorter prompt, or a smaller max_new_tokens value."
            ) from exc
        finally:
            if was_training:
                self.model.train()

    def export_merged(self, output_dir: str) -> None:
        """Merge sparse adapters and save a deployable model and tokenizer."""
        if not hasattr(self.model, "save_pretrained"):
            raise RuntimeError(
                "Merged export requires a Hugging Face model with save_pretrained()."
            )
        if self.tokenizer is None or not hasattr(self.tokenizer, "save_pretrained"):
            raise RuntimeError(
                "Merged export requires a tokenizer with save_pretrained()."
            )
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        self.model = merge_model_adapters(self.model)
        self.model.save_pretrained(str(output_path), safe_serialization=True)
        self.tokenizer.save_pretrained(str(output_path))

    def save_pretrained(self, output_dir: str | Path) -> None:
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        if hasattr(self.model, "save_pretrained"):
            self.model.save_pretrained(str(directory))
        else:
            torch.save(self.model.state_dict(), directory / "model_state.pt")
        if self.tokenizer is not None and hasattr(self.tokenizer, "save_pretrained"):
            self.tokenizer.save_pretrained(str(directory))
        for index, adapter in enumerate(self.adapters):
            adapter.save_pretrained(directory / "adapters" / f"layer_{index}")
        torch.save(
            {
                "optimizer_state_dict": self.optimizer.state_dict(),
                "step_count": self.optimizer.step_count,
                "task_step_count": self.optimizer.task_step_count,
                "memory_health": self.optimizer.memory_health,
                "myelin_coverage": self.optimizer.myelin_coverage,
                "sleep_cycles": self.optimizer.sleep_cycles,
                "active_params_pct": self.optimizer.active_params_pct,
                "base_lrs": self._base_lrs,
                "completed_training_run": self._completed_training_run,
            },
            directory / "optimizer_state.pt",
        )


__all__ = ["NeuroTrainer"]
