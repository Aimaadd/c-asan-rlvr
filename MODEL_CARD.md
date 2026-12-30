---
license: apache-2.0
base_model: mistralai/Ministral-3-8B-Instruct-2512-BF16
datasets:
- qimqd/c-asan-rlvr-bench
language:
- en
tags:
- grpo
- rlvr
- mistral3
- c
- memory-safety
- asan
- ubsan
- code-repair
pipeline_tag: text-generation
---

# `Ministral-3-8B-C-ASan-GRPO`

A post-trained version of [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) specialized for **C memory-safety bug fixing** using **GRPO (Group Relative Policy Optimization)** against a live **`clang` AddressSanitizer / UndefinedBehaviorSanitizer / LeakSanitizer** execution sandbox.

- **License:** Apache 2.0 (inherited from `mistralai/Ministral-3-8B-Instruct-2512-BF16`)
- **Primary Released Checkpoint:** **Step 100** (`best_adapter`, selected for balanced ID gain + positive OOD generalization + highest format/compile reliability; Step 250 metrics also reported below)
- **Multimodal Integrity:** `vision_tower` (Pixtral 0.4B) and `multi_modal_projector` were completely frozen during training; post-merge verification confirmed all **222 multimodal tensors are bit-for-bit unchanged**.

## Evaluation Results (Greedy `pass@1`, `T=0.0`, `seed=42`, `max_tokens=1536`)

| Model | `val_id` All (`n=120`) `pass@1` / `pass@4` | `val_id` Pure Sink-Fix* (`n=85`) `pass@1` / `pass@4` | `val_id` `fmt`/`cmp` | `val_ood` (`CWE-415/416`, `n=100`) `pass@1` / `pass@4` | `val_ood` `fmt`/`cmp` | `hack_rate` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ministral-3-8B` (Base) | 46.7% / 64.2% | 62.4% / 77.6% | 91.7% | 76.0% / 98.0% | 84.0% | 0.0% |
| **GRPO 8B — Step 100 (Released)** | **59.2%** / **70.8%** (+12.5) | **75.3%** / 81.2% (+12.9) | **97.5%** | **79.0%** / **99.0%** (+3.0) | **91.0%** | **0.0%** |
| GRPO 8B — Step 250 (Peak ID) | **64.2%** / **72.5%** (+17.5) | **75.3%** / 81.2% (+12.9) | 92.5% | 74.0% / 98.0% (-2.0) | 81.0% | **0.0%** |
| `Devstral-Small-2-24B` (FP8, 3× larger) | 53.3% / 58.3% | **75.3%** / 82.4% | 98.3% | **96.0%** / **100.0%** | 100.0% | **0.0%** |

*\*Pure sink-fix subset (`CWE-122, 127, 190, 401, 476`; excluding `goodG2B`-oracle-sensitive `CWE-121`/`CWE-126` where `Devstral 24B` achieves 100% ASan-clean rate with safe sink bounds checks whose stdout differs from Juliet's `goodG2B` source-resize reference). On `CWE-122, 127, 401, 476` (`n=68`), Step 100 achieves `92.6%` (`pass@4=100%`) and Step 250 ties `Devstral 24B` at `94.1%` (`pass@4=100%`).*

## Training Configuration

- **Hardware:** 1× NVIDIA H100 PCIe 80 GB HBM3, 24 vCPUs AMD EPYC 9334, 235 GB RAM (`/dev/shm` sandbox).
- **Stack:** `torch==2.14.0+cu130`, `transformers==5.27.1`, `vllm==0.36.0`, `trl==1.21.0`, `peft==0.22.0`.
- **Architecture & LoRA:** `Mistral3ForConditionalGeneration` (BF16), LoRA `r=32, alpha=64, dropout=0.0` on `language_model` projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`), `exclude_modules=r".*(vision_tower|multi_modal_projector).*"` (89,128,960 trainable params = `0.9895%`).
- **GRPO Hyperparameters:** `num_generations=8`, `per_device_train_batch_size=4`, `gradient_accumulation_steps=4`, `max_completion_length=1536`, `beta (KL)=0.04`, `lr=1e-5` (cosine, `warmup_ratio=0.05`), `max_grad_norm=1.0`, `vllm_mode="colocate"`, `vllm_gpu_memory_utilization=0.40`.
- **Shaped Reward:** `0.0` (invalid format / hack detected / compile error / timeout / RSS kill), `0.1` (compiles), `0.3` (passes functional oracle with sanitizer error), `1.0` (compiles + exact oracle + zero ASan/UBSan/LSan errors).
- **Dataset:** 509 `pass@8`-calibrated Juliet tasks (`487` contrast zone `1/8..6/8` + `22` hard `0/8`).
- **Wall Time:** 2h 25m 24s for 250 steps (Step 100 checkpoint selected on `val_id` + `val_ood` Pareto optimality).
- **W&B Run:** `https://forge.coreweave.com/wandb/qimqd/c-asan-rlvr/runs/xc8wby35`

## Usage (vLLM)

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="qimqd/Ministral-3-8B-C-ASan-GRPO",
    tokenizer_mode="mistral",
    dtype="bfloat16",
    limit_mm_per_prompt={"image": 0},
)
params = SamplingParams(temperature=0.0, max_tokens=1536)
# Format prompt with <think>...</think> + single ```c ... ``` block instruction.
```

## Intended Use & Limitations

- Designed for **defensive code repair, automated sanitizer remediation, and RLVR research** on C memory-safety bugs.
- Trained on single-file Juliet 1.3 modules; not benchmarked as a drop-in patcher for large multi-file repositories or kernel code.
- Should always be paired with compilation, unit tests, sanitizers, and human review before merging patches into production.

## Figures

![GRPO Training Curves](figures/grpo_training_curves.png)

![Per-CWE Comparison](figures/cwe_comparison.png)

![Systems Profiling](figures/systems_profiling.png)
