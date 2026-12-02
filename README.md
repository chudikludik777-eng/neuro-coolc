# Neuro-CoolC

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)
[![CUDA | Triton | PyTorch](https://img.shields.io/badge/Backend-CUDA%20%7C%20Triton%20%7C%20PyTorch-76b900.svg)](#backends)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**A scalable Continual Post-Training Engine for PyTorch.** Adapt a model to new domains sequentially while retaining useful prior capabilities, without making full-dataset retraining the default for every domain transition. Neuro-CoolC combines sparse parameter updates, orthogonal plasticity, and persistent task memory, from a single GPU to multi-GPU `torch.distributed` DDP deployments.

## Architecture

```mermaid
flowchart LR
    H[Hippocampus + Newton-Schulz Plasticity] --> M[Myelin Orthogonal Conflict Projection]
    M --> C[Native C++/CUDA Blockwise INT8/UINT8]
    C --> S[Sleep Consolidation]
```

The three biological-memory phases are applied around sparse active-row updates. Newton-Schulz matrix orthogonalization shapes plastic updates; conflict projection protects important rows; periodic consolidation softens low-magnitude update components.

## Install

```bash
pip install neuro-coolc
```

For Hugging Face model loading, datasets, and NF4 4-bit layers:

```bash
pip install "neuro-coolc[full]"
```

The package can be imported without Transformers or bitsandbytes. On compatible CUDA systems, the native extension is built lazily; Triton and PyTorch implementations are available as fallbacks.

## Five-line quickstart

```python
from neuro_coolc import NeuroTrainer
trainer = NeuroTrainer("Qwen/Qwen2.5-0.5B-Instruct", mode="8gb", lr="auto")
trainer.train([{"question": "2 + 2?", "answer": "4"}], steps=80, task_name="math")
trainer.train([{"question": "What is a plasmid?", "answer": "A self-replicating DNA molecule."}], steps=80, task_name="biology")
print(trainer.ask("What is a plasmid?", task_name="biology", do_sample=False))
```

Each `task_name` adds a task marker to the formatted examples. On later `train()` calls the trainer begins a new task while preserving optimizer memory. `ask()` uses deterministic generation by default. Export a merged deployment model with `trainer.export_merged("./model")`.

### Adapter depth and persistent resume

In NF4 mode, `top_blocks` defaults to the final four discovered transformer blocks. Set `top_blocks="all"` to adapt every discovered quantized block:

```python
trainer = NeuroTrainer(
    "Qwen/Qwen2.5-0.5B-Instruct",
    mode="4gb",
    top_blocks="all",
    lr="auto",
)
```

`save_pretrained()` stores model files and `optimizer_state.pt`, including moments, myelin scores, task counters, and diagnostics. Load the local checkpoint with `NeuroTrainer("./checkpoint", ...)` to resume state. In NF4 mode, use the same `top_blocks` setting when saving and resuming.

## Neuro-CoolC vs AdamW and LoRA

| Capability | Neuro-CoolC | AdamW full fine-tuning | LoRA |
|---|---|---|---|
| Sequential-domain workflow | Task transitions with persistent optimizer memory | Commonly needs replay or renewed training to retain earlier domains | Can isolate adapters by task; retention depends on adapter and training strategy |
| Update pattern | Sparse active rows with protected plastic memory | Dense parameter updates | Low-rank trainable matrices |
| Optimizer state | Blockwise quantized moments for sparse matrices | Full optimizer state for trainable parameters | Optimizer state for adapter parameters |
| Distributed training | PyTorch optimizer usable with DDP; synchronize model gradients across ranks | Supported through PyTorch DDP | Supported through the selected PEFT/training stack |
| Best fit | Continual post-training with explicit memory controls | Conventional full-model optimization | Parameter-efficient task adaptation |

These are architectural distinctions, not universal quality or speed guarantees. Benchmark each approach with the same model, data, compute budget, and evaluation protocol.

## Optimizer API

```python
from neuro_coolc import NeuroCoolC

optimizer = NeuroCoolC(
    model.parameters(),
    lr="auto",
    orthogonal_plasticity=True,
    ortho_steps=3,
)
loss = model(inputs).loss
loss.backward()
optimizer.step()
```

| Option | Default | Description |
|---|---:|---|
| `lr` | `"auto"` | Layer-adaptive base rate scaled by input width, with warmup and gradient-spike damping; positive numeric rates are also supported. |
| `orthogonal_plasticity` | `True` | Apply Newton-Schulz matrix orthogonalization to active plastic rows. |
| `ortho_steps` | `3` | Iterations of the Newton-Schulz orthogonalization. |
| `active_ratio` | `0.25` | Fraction of matrix rows selected for updates. |
| `route_every` | `4` | Cached active-row routing refresh cadence. |
| `hippocampus_steps` | `15` | Initial fast-acquisition window for each task. |
| `core_lr_scale` | `0.20` | Learning-rate multiplier for protected rows. |
| `protect_orthogonal` | `True` | Project conflicting gradient components away from protected-row memory. |
| `sleep_every` | `25` | Steps between soft consolidation passes. |
| `quantize_moments` | `True` | Store sparse Adam moments in blockwise INT8/UINT8 with FP16 scales. |

`get_diagnostics()` reports `memory_health`, `myelin_coverage`, `sleep_cycles`, and `active_params_pct`.

## Multi-GPU DDP

Neuro-CoolC is a regular PyTorch optimizer and can be used with `DistributedDataParallel`. Wrap the model, create the optimizer over its parameters on every rank, and run the same optimizer-step sequence and parameter ordering on each rank. DDP synchronizes gradients; Neuro-CoolC synchronizes scout-row routing from the optimizer step counter.

```python
import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from neuro_coolc import NeuroCoolC

dist.init_process_group(backend="nccl")
local_rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local_rank)
model = DDP(MyModel().to(local_rank), device_ids=[local_rank])
optimizer = NeuroCoolC(model.parameters(), lr="auto", orthogonal_plasticity=True)
loss = model(batch).loss
loss.backward()
optimizer.step()
```

Launch one process per GPU with `torchrun --nproc_per_node=NUM_GPUS train.py`. Production input pipelines should shard each dataset across ranks, and checkpoints should be coordinated by the application.

## Hugging Face Trainer

Pass the optimizer through the standard `optimizers` argument. A scheduler may be supplied in place of `None`; its current parameter-group learning rate is respected:

```python
from transformers import Trainer
from neuro_coolc import NeuroCoolC

optimizer = NeuroCoolC(model.parameters(), lr="auto")
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    optimizers=(optimizer, None),
)
trainer.train()
```

The same optimizer pattern is available to `SFTTrainer` through its `optimizers` argument.

## Continual protein adaptation with ESM-2

```python
import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer
from neuro_coolc import NeuroCoolC

model_id = "facebook/esm2_t6_8M_UR50D"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForMaskedLM.from_pretrained(model_id).cuda()
optimizer = NeuroCoolC(model.parameters(), lr="auto", orthogonal_plasticity=True)
inputs = tokenizer(["MKTAYIAKQRQISFVKSHFSRQ"], return_tensors="pt").to("cuda")
loss = model(**inputs, labels=inputs["input_ids"]).loss
loss.backward()
optimizer.step()
```

## Benchmarks

Sequential-domain measurement for `Qwen/Qwen2.5-3B`: 150 GSM8K steps followed by 150 MedMCQA steps, with automatic learning rate and orthogonal plasticity.

| Metric | Reported result |
|---|---:|
| MedMCQA loss change | **-0.5877** |
| GSM8K retention delta after MedMCQA | **+0.0740** |
| Peak VRAM | **6.66 GB** |

Multi-model suite throughput:

| Benchmark | Reported throughput |
|---|---:|
| Sequential-domain suite | **476–567 tok/s** |

![Neuro-CoolC Benchmarks](https://raw.githubusercontent.com/chudikludik777-eng/neuro-coolc/main/assets/benchmarks.png)

These measurements describe specific runs and are not performance guarantees. Results depend on model revision, data, hardware, precision, and software versions.

An NF4 Tesla T4 evaluation on `Qwen/Qwen2.5-1.5B` reported 250–407 tok/s, 3.45 GB peak VRAM, a GSM8K retention change of +0.077 after MedMCQA training, and a MedMCQA loss change of -0.777.

## Data, safety, and backends

`NeuroTrainer.train()` accepts JSONL, JSON, CSV, TXT, Hugging Face `Dataset`, lists of strings, and supported instruction/question records. It tokenizes the dataset once on CPU, packs sequences without sending padding tokens to the model, clips gradients, and reports training diagnostics.

On CUDA, the optimizer prefers the native C++/CUDA kernel, then Triton, then PyTorch. The extension supports FP16, BF16, and FP32 weights/gradients with blockwise quantized moments. Building the extension requires a compatible CUDA toolkit, `nvcc`, and platform C++ compiler. If unavailable, the Python package remains importable and uses a fallback.

Numerical safeguards include non-finite loss checks, gradient clipping, bounded early updates, protected-row conflict projection, and soft consolidation. Sparse updates and quantized moments can reduce state and compute costs, but do not guarantee a fixed memory ceiling or eliminate forgetting for every task.

## Reproducible benchmark suite

Run the GSM8K → MedMCQA multi-model benchmark:

```bash
python examples/benchmark_suite.py --models Qwen/Qwen2.5-1.5B meta-llama/Llama-3.2-1B google/gemma-2-2b --mode 4gb --steps-per-domain 100 --seed 1729 --output-dir benchmark-results
```

The script downloads public datasets with `datasets`; some model repositories may require Hugging Face authentication. It writes JSON and Markdown reports with losses, retention, throughput, peak CUDA allocation, backend availability, and optimizer diagnostics.
