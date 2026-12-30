# `c-asan-rlvr` — Verifiable RLVR (GRPO) Post-Training of `Ministral-3-8B` for C Memory-Safety Bug Fixing

Post-training [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16) (8.9B, Apache 2.0) with **Group Relative Policy Optimization (GRPO)** against a deterministic, anti-reward-hacking **`clang` ASan / UBSan / LeakSanitizer** execution sandbox on a single **NVIDIA H100 PCIe 80 GB**.

- **Model (recommended checkpoint, Step 100):** [`qimqd/Ministral-3-8B-C-ASan-GRPO`](https://huggingface.co/qimqd/Ministral-3-8B-C-ASan-GRPO)
- **Benchmark & RLVR Dataset:** [`qimqd/c-asan-rlvr-bench`](https://huggingface.co/datasets/qimqd/c-asan-rlvr-bench) *(public-domain NIST/SAMATE Juliet 1.3 derivative)*
- **GitHub Repository:** [`Aimaadd/c-asan-rlvr`](https://github.com/Aimaadd/c-asan-rlvr)
- **Full Technical Report:** [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) · **Case Studies:** [`docs/case_studies.md`](docs/case_studies.md)
- **W&B Runs:** Smoke 15 ([`mp92m3mk`](https://forge.coreweave.com/wandb/qimqd/c-asan-rlvr/runs/mp92m3mk)) · Full 250 ([`xc8wby35`](https://forge.coreweave.com/wandb/qimqd/c-asan-rlvr/runs/xc8wby35)) · Raw CSV/JSON exports in [`docs/wandb_runs/`](docs/wandb_runs/)

---

## Headline Results (Greedy `pass@1`, `T=0.0`, `seed=42`, `max_tokens=1536`)

All models were evaluated with identical prompts, identical chat templates (`tokenizer_mode="mistral"`), identical `bwrap` + `clang -O1 -g -fsanitize=address,undefined` verification, and zero reward-hacking bypasses (`hack_rate = 0.0%` across all runs).

### 1. Overall & Pure Sink-Fix Summary

| Model | Params | `val_id` All (`n=120`, 23 templates) `pass@1` / `pass@4` | `val_id` **Pure Sink-Fix*** (`n=85`, 5 CWEs) `pass@1` / `pass@4` | `val_id` `fmt`/`cmp` | `val_ood` Unseen CWEs (`n=100`, CWE-415/416) `pass@1` / `pass@4` | `val_ood` `fmt`/`cmp` | `hack_rate` | Avg Tokens (`val_id` / `val_ood`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Ministral-3-8B` (Base) | 8.9B | 46.7% / 64.2% | 62.4% / 77.6% | 91.7% | 76.0% / 98.0% | 84.0% | **0.0%** | 991 / 963 |
| **GRPO 8B — Step 100** *(Released)* | 8.9B | **59.2%** / **70.8%** (+12.5) | **75.3%** / 81.2% (+12.9) | **97.5%** | **79.0%** / **99.0%** (+3.0) | **91.0%** | **0.0%** | 841 / 836 |
| GRPO 8B — Step 250 *(Peak ID)* | 8.9B | **64.2%** / **72.5%** (+17.5) | **75.3%** / 81.2% (+12.9) | 92.5% | 74.0% / 98.0% (-2.0) | 81.0% | **0.0%** | 883 / 915 |
| `Devstral-Small-2-24B` (FP8) | 24B | 53.3% / 58.3% | **75.3%** / 82.4% | 98.3% | **96.0%** / **100.0%** | 100.0% | **0.0%** | 633 / 551 |

*\*On the 5 pure sink-fix ID CWEs (`CWE-122, 127, 190, 401, 476`; zero `goodG2B` stdout ambiguity), **GRPO-100 matches the 3× larger `Devstral-Small-2-24B` (`75.3%` `pass@1`)** with higher compile/format reliability (`98.8%` vs `97.6%`), and on `CWE-122, 127, 401, 476` (`n=68`) both GRPO-250 (`94.1%`) and GRPO-100 (`92.6%`) tie/approach `Devstral 24B` (`94.1%`, `pass@4 = 100.0%`).*

### 2. Per-CWE Greedy `pass@1` Breakdown

| Split | CWE | Vulnerability Class | `n` | Base 8B | GRPO Step 100 | GRPO Step 250 | Devstral 24B (FP8) |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| ID | `CWE-122` | Heap Buffer Overflow | 17 | 88.2% | **94.1%** | **94.1%** | 100.0% |
| ID | `CWE-127` | Buffer Underread | 17 | 58.8% | **88.2%** | **100.0%** | 88.2% |
| ID | `CWE-401` | Memory Leak (LSan) | 17 | 100.0% | 94.1% | 94.1% | 100.0% |
| ID | `CWE-476` | NULL Pointer Dereference | 17 | 64.7% | **94.1%** | 88.2% | 88.2% |
| ID | `CWE-190` | Signed Integer Overflow (UBSan) | 17 | 0.0% | **5.9%** | 0.0% | 0.0% |
| ID† | `CWE-121` | Stack Buffer Overflow (`CWE-806`) | 18 | 16.7% | 38.9% | 72.2% | 0.0% *(100% ASan-clean†)* |
| ID† | `CWE-126` | Buffer Overread | 17 | 0.0% | 0.0% | 0.0% | 0.0% *(100% ASan-clean†)* |
| **OOD** | **`CWE-415`** | **Double Free (unseen CWE)** | **50** | 84.0% | **92.0%** (+8.0) | 82.0% | 100.0% |
| **OOD** | **`CWE-416`** | **Use-After-Free (unseen CWE)** | **50** | 68.0% | 66.0% | 66.0% | 92.0% |

> **† Honest Oracle-Bias Diagnostic (`CWE-121` & `CWE-126`):**
> Auditing `Devstral-Small-2-24B`'s `0.0%` strict score on `CWE-121` revealed **`100.0%` ASan-clean rate** — its fixes were safe sink bounds checks (`copyLen = min(dataLen, sizeof(dest) - 1)`), leaving `data` at 99 `'A'`s, whereas Juliet's `goodG2B` reference truncated the source buffer to 49 `'A'`s (`memset(data, 'A', 50 - 1)`). We report the **pure sink-fix subset (`n=85`)** alongside overall scores and release **Step 100** as our primary checkpoint for its balanced ID (`+12.5`), OOD (`+3.0`), and format/compile (`97.5%` / `91.0%`) gains. See full post-mortem in [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md).

---

## Figures

![GRPO Training Curves](docs/figures/grpo_training_curves.png)

![Per-CWE Comparison](docs/figures/cwe_comparison.png)

![ML Systems Profiling & vLLM/HF Parity](docs/figures/systems_profiling.png)

---

## Key Technical Highlights

- **Multimodal `Mistral3ForConditionalGeneration` Surgery:** Froze `vision_tower` (Pixtral 0.4B) and `multi_modal_projector`, applied LoRA `r=32, alpha=64` with `exclude_modules=r".*(vision_tower|multi_modal_projector).*"` (89.1M trainable params = `0.9895%`), verified **222/222 multimodal tensors bit-for-bit unchanged** post-merge.
- **Sub-Second Anti-Reward-Hacking Sandbox:** `clang -O1 -g -fsanitize=address,undefined` + `bubblewrap` + `hard_rss_limit_mb=512` on `/dev/shm` tmpfs. **64 parallel verifications in `0.792 s`** on 24 EPYC cores — just **`1.4%` (`0.39 s`) of each GRPO step**. Caught real `#pragma GCC diagnostic pop` attempts live during training (`hack_rate → 0.0%`).
- **Colocated `trl==1.21.0` + `vllm==0.36.0` on 1× H100:** `28.47 s/step` mean (`vLLM.generate`: `15.04 s` = `52.8%`, `sync_weights`: `0.21 s` = `0.7%`), `|Δ log p| = 0.01035` vLLM↔HF parity across all 250 steps, `kl = 0.0104`, `entropy = 0.855`, `~63 GB` peak VRAM.
- **Zero-Leakage Calibrated Dataset:** `19,964` Juliet `.c` files → `2,443` verified (no comments, 15 forbidden substrings scrubbed, `dual_buf_swap` filtered, `template_group` zero-overlap splits) → `pass@8` calibration (`487` contrast + `22` hard = `509` tasks; `frac_zero_std = 0.0` on smoke test `mp92m3mk`).

---

## Repository Structure

```text
c-asan-rlvr/
├── data/                    # schema.py, prompts.py, sanitizer.py, build_dataset.py
├── sandbox/                 # static_guard.py, runner.py, verifier.py
├── train/                   # train_grpo.py
├── eval/                    # calibrate_and_eval.py, merge_lora.py, plot_results.py, plot_systems.py
├── scripts/                 # smoke_mistral3.py, export_wandb_runs.py, publish_hf.py
├── tests/                   # 72 passing pytest checks
├── docs/
│   ├── TECHNICAL_REPORT.md  # Full engineering report (Phases 0–4)
│   ├── case_studies.md      # 3 real before/after diffs (CWE-127, CWE-476, OOD CWE-416)
│   ├── figures/             # grpo_training_curves.png, cwe_comparison.png, systems_profiling.png
│   └── wandb_runs/          # Non-downsampled CSV histories & JSON summaries (mp92m3mk, xc8wby35)
├── DATASET_CARD.md
├── MODEL_CARD.md
└── LICENSE                  # Apache 2.0
```

## Quick Reproduction

```bash
.venv/bin/pytest -v tests/
.venv/bin/python data/build_dataset.py --juliet-dir /scratch/juliet-raw --output-dir /scratch/c-asan-rlvr/data --target-train 850 --target-val-id 120 --target-val-ood 100 --workers 24 --seed 42
.venv/bin/python eval/calibrate_and_eval.py --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --dataset /scratch/c-asan-rlvr/data/train.jsonl --output-dir /scratch/c-asan-rlvr/runs/calibrate_train --calibrated-out /scratch/c-asan-rlvr/data/train_calibrated.jsonl --mode calibrate --n-samples 8 --hard-quota-frac 0.15
.venv/bin/python train/train_grpo.py --train-file /scratch/c-asan-rlvr/data/train_calibrated.jsonl --val-file /scratch/c-asan-rlvr/data/val_id.jsonl --output-dir /scratch/c-asan-rlvr/checkpoints/grpo_full --max-steps 250 --save-steps 50 --eval-steps 50 --eval-max-tasks 28
.venv/bin/python eval/merge_lora.py --adapter-dir /scratch/c-asan-rlvr/checkpoints/grpo_full/best_adapter --output-dir /scratch/c-asan-rlvr/merged_model_step100
.venv/bin/python scripts/export_wandb_runs.py && .venv/bin/python eval/plot_results.py && .venv/bin/python eval/plot_systems.py
```

## License

Code released under **Apache 2.0** ([`LICENSE`](LICENSE)). Model weights inherit **Apache 2.0** from `mistralai/Ministral-3-8B-Instruct-2512-BF16`. Benchmark dataset derived from public-domain **NIST/SAMATE Juliet 1.3** (released under **CC0-1.0**).
