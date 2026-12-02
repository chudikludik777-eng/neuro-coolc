"""Reproducible sequential-domain benchmark for Neuro-CoolC.

Example:
    python examples/benchmark_suite.py --steps-per-domain 100 --mode 4gb
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import sys
import time
from pathlib import Path
from typing import Any

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_coolc import NeuroTrainer, __version__
from neuro_coolc.cuda_backend import cuda_ext_ready, extension_load_error

DEFAULT_MODELS = [
    "Qwen/Qwen2.5-1.5B",
    "meta-llama/Llama-3.2-1B",
    "google/gemma-2-2b",
]


def _gsm_record(record: dict[str, Any]) -> str:
    return (
        f"### Question:\n{record['question']}\n\n"
        f"### Answer:\n{record['answer']}"
    )


def _medmcqa_record(record: dict[str, Any]) -> str:
    choices = "\n".join(
        f"{label}. {record.get(field, '')}"
        for label, field in zip("ABCD", ("opa", "opb", "opc", "opd"))
        if record.get(field)
    )
    correct = int(record.get("cop", 0) or 0)
    answer = record.get(f"op{'abcd'[correct - 1]}", "") if 1 <= correct <= 4 else ""
    explanation = str(record.get("exp") or "").strip()
    response = f"{'ABCD'[correct - 1]}. {answer}".strip(". ") if answer else ""
    if explanation:
        response = f"{response}\n\nExplanation: {explanation}".strip()
    return (
        f"### Question:\n{record['question']}\n\n"
        f"### Choices:\n{choices}\n\n### Answer:\n{response}"
    )


def load_benchmark_domains(
    train_samples: int, eval_samples: int
) -> tuple[list[str], list[str], list[str], list[str]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Install the 'full' dependencies to download GSM8K and MedMCQA datasets"
        ) from exc

    gsm_train = load_dataset("openai/gsm8k", "main", split=f"train[:{train_samples}]")
    gsm_eval = load_dataset("openai/gsm8k", "main", split=f"test[:{eval_samples}]")
    med_train = load_dataset(
        "openlifescienceai/medmcqa", split=f"train[:{train_samples}]"
    )
    med_eval = load_dataset(
        "openlifescienceai/medmcqa", split=f"validation[:{eval_samples}]"
    )
    return (
        [_gsm_record(item) for item in gsm_train],
        [_gsm_record(item) for item in gsm_eval],
        [_medmcqa_record(item) for item in med_train],
        [_medmcqa_record(item) for item in med_eval],
    )


@torch.no_grad()
def evaluate_loss(
    trainer: NeuroTrainer,
    texts: list[str],
    *,
    batch_size: int,
) -> float:
    packed, lengths = trainer._pack_sequences(texts)
    was_training = trainer.model.training
    trainer.model.eval()
    weighted_loss = 0.0
    target_tokens = 0
    for start in range(0, packed.shape[0], batch_size):
        indices = torch.arange(start, min(start + batch_size, packed.shape[0]))
        actual_lengths = lengths.index_select(0, indices)
        if bool((actual_lengths != actual_lengths[0]).any()):
            for index in indices.tolist():
                length = int(lengths[index].item())
                batch = packed[index : index + 1, :length].to(trainer.device)
                output = trainer.model(input_ids=batch, labels=batch)
                count = max(length - 1, 0)
                weighted_loss += float(output.loss.item()) * count
                target_tokens += count
            continue
        length = int(actual_lengths[0].item())
        batch = packed.index_select(0, indices)[:, :length].to(trainer.device)
        output = trainer.model(input_ids=batch, labels=batch)
        count = max((length - 1) * batch.shape[0], 0)
        weighted_loss += float(output.loss.item()) * count
        target_tokens += count
    if was_training:
        trainer.model.train()
    return weighted_loss / max(target_tokens, 1)


def benchmark_model(
    model_name: str,
    domains: tuple[list[str], list[str], list[str], list[str]],
    args: argparse.Namespace,
) -> dict[str, Any]:
    gsm_train, gsm_eval, med_train, med_eval = domains
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    started = time.perf_counter()
    trainer = NeuroTrainer(
        model_name,
        mode=args.mode,
        protect_memory=True,
        max_length=args.max_length,
    )
    initial_gsm = evaluate_loss(trainer, gsm_eval, batch_size=args.eval_batch_size)
    initial_med = evaluate_loss(trainer, med_eval, batch_size=args.eval_batch_size)

    trainer.optimizer.begin_new_task()
    gsm_started = time.perf_counter()
    trainer.train(gsm_train, steps=args.steps_per_domain, batch_size=args.batch_size)
    gsm_seconds = time.perf_counter() - gsm_started
    gsm_train_tokens = trainer.last_train_tokens
    after_gsm_gsm = evaluate_loss(
        trainer, gsm_eval, batch_size=args.eval_batch_size
    )
    after_gsm_med = evaluate_loss(
        trainer, med_eval, batch_size=args.eval_batch_size
    )
    gsm_peak_vram_gb = (
        torch.cuda.max_memory_allocated(trainer.device) / 1024**3
        if trainer.device.type == "cuda"
        else 0.0
    )

    trainer.optimizer.begin_new_task()
    med_started = time.perf_counter()
    trainer.train(med_train, steps=args.steps_per_domain, batch_size=args.batch_size)
    med_seconds = time.perf_counter() - med_started
    after_med_gsm = evaluate_loss(
        trainer, gsm_eval, batch_size=args.eval_batch_size
    )
    after_med_med = evaluate_loss(
        trainer, med_eval, batch_size=args.eval_batch_size
    )

    med_train_tokens = trainer.last_train_tokens
    tokens_per_second = (gsm_train_tokens + med_train_tokens) / max(
        gsm_seconds + med_seconds, 1e-9
    )
    med_peak_vram_gb = (
        torch.cuda.max_memory_allocated(trainer.device) / 1024**3
        if trainer.device.type == "cuda"
        else 0.0
    )
    peak_vram_gb = max(gsm_peak_vram_gb, med_peak_vram_gb)
    example_parameter = next(
        (parameter for group in trainer.optimizer.param_groups for parameter in group["params"]),
        None,
    )
    native_cuda_active = bool(
        example_parameter is not None
        and cuda_ext_ready(example_parameter)
    )

    report = {
        "model": model_name,
        "neuro_coolc_version": __version__,
        "mode": args.mode,
        "seed": args.seed,
        "steps_per_domain": args.steps_per_domain,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "gsm8k_loss_before": initial_gsm,
        "gsm8k_loss_after_gsm8k": after_gsm_gsm,
        "gsm8k_loss_after_medmcqa": after_med_gsm,
        "gsm8k_forgetting_delta": after_med_gsm - after_gsm_gsm,
        "medmcqa_loss_before": initial_med,
        "medmcqa_loss_after_gsm8k": after_gsm_med,
        "medmcqa_loss_after_medmcqa": after_med_med,
        "medmcqa_loss_change": after_med_med - after_gsm_med,
        "throughput_tokens_per_second": tokens_per_second,
        "peak_cuda_memory_gb": peak_vram_gb,
        "native_cuda_active": native_cuda_active,
        "native_cuda_fallback_reason": extension_load_error(),
        "optimizer_diagnostics": trainer.optimizer.get_diagnostics(),
        "software": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        },
        "device": (
            torch.cuda.get_device_name(trainer.device)
            if trainer.device.type == "cuda"
            else "cpu"
        ),
        "datasets": {
            "math": "openai/gsm8k",
            "medicine": "openlifescienceai/medmcqa",
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    return report


def write_reports(results: list[dict[str, Any]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    headers = [
        "Model",
        "GSM8K before",
        "GSM8K after math",
        "GSM8K after medicine",
        "Forgetting Δ",
        "MedMCQA before",
        "MedMCQA after",
        "Med Δ",
        "tok/s",
        "Peak VRAM GB",
        "Native CUDA",
    ]
    rows = []
    for result in results:
        if result.get("error"):
            rows.append([result["model"], f"ERROR: {result['error']}"] + [""] * 9)
            continue
        rows.append(
            [
                result["model"],
                f'{result["gsm8k_loss_before"]:.4f}',
                f'{result["gsm8k_loss_after_gsm8k"]:.4f}',
                f'{result["gsm8k_loss_after_medmcqa"]:.4f}',
                f'{result["gsm8k_forgetting_delta"]:+.4f}',
                f'{result["medmcqa_loss_before"]:.4f}',
                f'{result["medmcqa_loss_after_medmcqa"]:.4f}',
                f'{result["medmcqa_loss_change"]:+.4f}',
                f'{result["throughput_tokens_per_second"]:.1f}',
                f'{result["peak_cuda_memory_gb"]:.2f}',
                "yes" if result["native_cuda_active"] else "no",
            ]
        )
    lines = [
        "# Neuro-CoolC Sequential-Domain Benchmark",
        "",
        "Sequential GSM8K → MedMCQA comparison. Throughput uses the trainer's actual count of non-padding packed tokens divided by end-to-end training wall time.",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    lines.extend(
        [
            "",
            "Configuration and per-model diagnostics are in `benchmark_results.json`.",
            "Run metadata includes seed, mode, sequence length, batch size, and per-domain steps.",
        ]
    )
    (output_dir / "benchmark_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--mode", choices=("4gb", "8gb", "16gb"), default="4gb")
    parser.add_argument("--steps-per-domain", type=int, default=100)
    parser.add_argument("--train-samples", type=int, default=512)
    parser.add_argument("--eval-samples", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("benchmark-results")
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if min(
        args.steps_per_domain,
        args.train_samples,
        args.eval_samples,
        args.batch_size,
        args.eval_batch_size,
        args.max_length,
    ) < 1:
        raise SystemExit("step, sample, batch, and sequence sizes must be positive")
    domains = load_benchmark_domains(args.train_samples, args.eval_samples)
    results = []
    for model_name in args.models:
        print(f"Benchmarking {model_name} (seed={args.seed}, mode={args.mode})")
        try:
            results.append(benchmark_model(model_name, domains, args))
        except Exception as exc:
            results.append(
                {
                    "model": model_name,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            print(f"FAILED: {model_name}: {type(exc).__name__}: {exc}")
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    write_reports(results, args.output_dir)
    print(f"Reports written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
