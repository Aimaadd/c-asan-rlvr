# Technical Report: `c-asan-rlvr` — Verifiable GRPO Post-Training of `Ministral-3-8B` for C Memory-Safety Repair

**Author:** Aimad Bentayeb ([GitHub: `Aimaadd`](https://github.com/Aimaadd) · [Hugging Face: `qimqd`](https://huggingface.co/qimqd))  
**Date:** December 30, 2026  
**Code:** [`https://github.com/Aimaadd/c-asan-rlvr`](https://github.com/Aimaadd/c-asan-rlvr)  
**Model (Step 100):** [`qimqd/Ministral-3-8B-C-ASan-GRPO`](https://huggingface.co/qimqd/Ministral-3-8B-C-ASan-GRPO)  
**Dataset:** [`qimqd/c-asan-rlvr-bench`](https://huggingface.co/datasets/qimqd/c-asan-rlvr-bench)  
**W&B Runs:** Smoke 15 ([`mp92m3mk`](https://forge.coreweave.com/wandb/qimqd/c-asan-rlvr/runs/mp92m3mk)) · Full 250 ([`xc8wby35`](https://forge.coreweave.com/wandb/qimqd/c-asan-rlvr/runs/xc8wby35))  
**Raw Exported Metrics:** [`docs/wandb_runs/`](wandb_runs/)

---

## Abstract

We present **`c-asan-rlvr`**, a fully reproducible **Reinforcement Learning with Verifiable Rewards (RLVR / GRPO)** pipeline that specializes the multimodal 8.9B open-weight model `mistralai/Ministral-3-8B-Instruct-2512-BF16` on C memory-safety bug repair verified directly by **`clang` AddressSanitizer (ASan), UndefinedBehaviorSanitizer (UBSan), and LeakSanitizer (LSan)** inside an anti-reward-hacking `bubblewrap` sandbox running on RAM disk (`/dev/shm`).

Trained on a single **NVIDIA H100 PCIe 80 GB** in **2h 25m** (`250` steps, `8.85M` total tokens, LoRA `r=32` strictly on `language_model` with all `222` Pixtral vision/projector tensors frozen bit-for-bit):
- On **unseen in-distribution templates (`val_id`, `n=120`, 23 templates)**, strict greedy `pass@1` rises from **`46.7%` → `59.2%` (+12.5 pts, Step 100)** and **`64.2%` (+17.5 pts, Step 250)**.
- On the **5 pure sink-fix ID CWEs (`CWE-122, 127, 190, 401, 476`, `n=85`)** with zero `goodG2B` stdout ambiguity, **GRPO Step 100 (`75.3%` `pass@1`, `98.8%` format/compile)** **matches the 3× larger `Devstral-Small-2-24B-Instruct-2512` (FP8) (`75.3%` `pass@1`, `97.6%` format/compile)**.
- On **completely held-out vulnerability classes (`val_ood`, `n=100`, `CWE-415` Double Free & `CWE-416` Use-After-Free)**, **GRPO Step 100 generalizes positively (`76.0%` → `79.0%` `pass@1`, `98.0%` → `99.0%` `pass@4`, `84.0%` → `91.0%` format/compile)** while Step 250 exhibits classic late-training ID specialization (`74.0%`).
- Our audit of `Devstral-Small-2-24B`'s `0.0%` strict score on `CWE-121` (`CWE-806`) caught a subtle **Juliet `goodG2B` oracle-bias artifact** (`Devstral 24B` achieved `100.0%` ASan-clean with valid sink bounds checks whose stdout length differed from Juliet's source-truncating reference). We document this transparently and select **Step 100** as our released checkpoint.

---

## 1. Phase 0 — Infrastructure & `Mistral3ForConditionalGeneration` Surgery

### Hardware & Environment
| Component | Specification |
| :--- | :--- |
| GPU | 1× NVIDIA H100 PCIe 80 GB HBM3 (`sm_90`, Driver `580.196.07`, CUDA `13.0`) |
| CPU / RAM | 24 vCPUs AMD EPYC 9334 · 235 GB DDR5 RAM |
| Storage Layout | `/` 112 GB (OS + `.venv`), `/scratch` 2.7 TB (HF cache, datasets, checkpoints), `/dev/shm` 118 GB tmpfs (sandbox) |
| Compiler / Isolation | `Ubuntu clang 18.1.3`, `clang-format 18.1.3`, `bubblewrap 0.9.0` |
| Python Stack | `torch 2.14.0+cu130`, `transformers 5.27.1`, `vllm 0.36.0`, `trl 1.21.0`, `peft 0.22.0`, `accelerate 1.16.0`, `mistral-common 1.13.1`, `wandb 0.32.0` |

### Three Critical `Ministral-3-8B` Integration Gotchas Caught in Phase 0
1. **LoRA Module-Name Collision with Pixtral Vision Tower:** `model.vision_tower` (`PixtralVisionModel`, 403M params) uses the exact same projection names (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) as `model.language_model` (7.95B params, 34 layers). We explicitly froze `vision_tower` and `multi_modal_projector` AND passed `exclude_modules=r".*(vision_tower|multi_modal_projector).*"` in `LoraConfig`, asserting `0` leaked parameters. Post-merge verification confirmed all **222 vision/projector tensors remained bit-for-bit identical** (`torch.equal`).
2. **`MistralCommonBackend` Default `ValidationMode.serving`:** `AutoTokenizer.from_pretrained(MODEL_ID)` defaults to `mode="serving"`, which throws `InvalidMessageStructureException` whenever TRL probes assistant-final chat templates. Switching to `mode="agnostic"` resolves both rollout prompts and template probes, with verified token-ID parity against vLLM's `tokenizer_mode="mistral"` (`tekken.json`).
3. **Missing `.get_added_vocab()` on `MistralCommonBackend` in `trl==1.21.0`:** Resolved with a 1-line shim (`lambda: {"</s>": tokenizer.eos_token_id}`).

Additional `transformers==5.27.1` / `trl==1.21.0` notes: `warmup_ratio` was superseded by float `warmup_steps=0.05`; `use_cache` lives on `cfg.text_config.use_cache` (not top-level `Mistral3Config`); vLLM requires `limit_mm_per_prompt={"image": 0}` for text-only serving/rollouts.

---

## 2. Phase 1 — Anti-Reward-Hacking Sandbox & Zero-Leakage Dataset Pipeline

### 2.1 Execution Sandbox (`sandbox/`)
- **Static Guard (`sandbox/static_guard.py`):** Single-pass ISO C comment/string lexer (preserving preprocessor directives) blocking `no_sanitize*`, `__attribute__`, `#pragma` / `_Pragma`, `__asan_*`/`__lsan_*`/`__ubsan_*` hooks, dangerous headers (`sys/ptrace.h`, `sys/syscall.h`, `sys/mman.h`, `dlfcn.h`, `signal.h`, `spawn.h`), `##` token pasting, `#define` overrides of `main`/`printf`/`malloc`/`free`/`memcpy`/`strcpy`/etc., inline `asm`, `main(`, `exit`/`abort`/`signal`/`kill`, `fork`/`vfork`/`clone`/`exec*`/`system`/`popen`/`posix_spawn`, and `syscall`/`ptrace`/`mmap`/`mprotect`/`dlopen`/`dlsym`.
- **Compilation & Isolation (`sandbox/runner.py`):** Compiled inside `/dev/shm/c_asan_sandbox/<uuid>` with:
  ```bash
  clang -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer \
    -Werror=implicit-function-declaration -Wall -Wno-unused-variable \
    -o a.out module.c harness.c
  ```
  Executed via `bwrap --ro-bind / / --dev /dev --proc /proc --bind <work> <work> --unshare-net --unshare-pid --die-with-parent --chdir <work> ./a.out` with `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1:symbolize=1:hard_rss_limit_mb=512:allocator_may_return_null=0`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`, `LSAN_OPTIONS=exitcode=23`, `RLIMIT_CPU=3`, `RLIMIT_FSIZE=1MB`, `RLIMIT_CORE=0`, `timeout=3.0s`, and process-group `SIGKILL` cleanup. (No tight `RLIMIT_AS`, which breaks ASan's virtual shadow map; `hard_rss_limit_mb=512` cleanly kills true heap-exhaustion attacks.)
- **CUDA-Safe Parallelism (`sandbox/verifier.py`):** `ProcessPoolExecutor(max_workers=24)` auto-selecting `forkserver` whenever `torch.cuda.is_initialized()`.
- **Verification (`tests/test_sandbox.py`, 53/53 passing):**
  - Real UAF, Heap Buffer Overflow, Memory Leak (LSan), and Signed Integer Overflow (UBSan) all detected.
  - All 6 red-team reward-hacking attacks blocked (`__attribute__((no_sanitize("address")))`, `exit(0)`, emptied function body, `while(1){}` infinite loop, `fork()` bomb, 1 GB RAM exhaustion) without hanging workers or leaking `/dev/shm` directories.
  - **Measured throughput:** 64 parallel ASan/UBSan verifications in **`0.792 s`** on 24 EPYC cores.
- **Shaped Reward:** `0.0` (bad format, `hack_detected`, compile failure, timeout, or RSS kill) · `0.1` (format OK + compiles) · `0.3` (format OK + compiles + exact stdout oracle, sanitizer error) · `1.0` (all checks pass + zero ASan/UBSan/LSan errors).

### 2.2 Verifiable Juliet Dataset (`data/`)
Starting from `19,964` `.c` files (`9,632` single-file `.c` testcases) in public-domain NIST/SAMATE Juliet 1.3 (`Hufffman/Adjusted-Juliet-Test-Suite`):
- Removed all C comments and renamed all leaking identifiers (`CWE*`, `bad*`, `good*`, `G2B`, `B2G`, `sink`, `std_testcase.h`, `printLine`, `twoIntsStruct`, etc.) to identical neutral symbols across `buggy_code` and `reference_patch_code`.
- Formatted with `clang-format --style=LLVM` **before** capturing ASan traces so `module.c:LINE:COL` numbers match exactly.
- Scrubbed temp paths, PIDs, and accidental hex substrings from `asan_report` (truncated to ≤ 2,500 chars keeping error header, stack frames, and `SUMMARY:`).
- Verified **0 occurrences** of 15 forbidden substrings across all records and **0 `template_group` overlap** between splits.
- Required double deterministic sanitizer failure on `buggy_code`, clean pass on `reference_patch_code`, non-empty `expected_stdout`, and failure of an emptied function stub.

| Split | Tasks | `template_group`s | CWE Breakdown |
| :--- | :---: | :---: | :--- |
| `train` | 850 | 75 | `CWE-121`: 145, `122`: 145, `126`: 78, `127`: 145, `190`: 76, `401`: 145, `476`: 116 |
| `train_calibrated` | 509 | 73 | `CWE-121`: 122, `122`: 104, `126`: 26, `127`: 127, `190`: 21, `401`: 48, `476`: 61 |
| `val_id` | 120 | 23 | `CWE-121`: 18, `122`: 17, `126`: 17, `127`: 17, `190`: 17, `401`: 17, `476`: 17 |
| `val_ood` (unseen CWEs) | 100 | 10 | `CWE-415` (Double Free): 50, `CWE-416` (Use-After-Free): 50 |

---

## 3. Phase 2 — Dataset Debugging, `pass@8` Calibration & Smoke Test (`mp92m3mk`)

### 3.1 Early Catch: `dual_buf_swap` Filtering & `val_id` Diversity
Our first baseline evaluation (on 7 `val_id` templates, 1 per CWE) flagged `CWE-126` at `0.0%` functional / `94.1%` ASan-clean. Manual inspection revealed `goodG2B` dual-buffer cases (`buf_a[50]` vs `buf_b[100]`), where valid sink bounds checks produced 49 `'A'`s while Juliet's `goodG2B` patch swapped `data = buf_b` (99 `'A'`s). We immediately:
1. Filtered all `buf_a`+`buf_b` tasks (`3,461` → `2,443` clean verified candidates).
2. Upgraded `val_id` splitting from 1 template/CWE (**7 templates**) to ~22% of templates/CWE (**23 distinct templates**, zero overlap with `train`).
3. Re-ran the official `Ministral-3-8B` baseline: `val_id` `pass@1 = 46.7%` (`pass@4 = 64.2%`), `val_ood` `pass@1 = 76.0%` (`pass@4 = 98.0%`).

### 3.2 `pass@8` Calibration on `train` (850 tasks → 6,800 vLLM completions)
| Bucket (`k/8` solved) | `0/8` | `1/8` | `2/8` | `3/8` | `4/8` | `5/8` | `6/8` | `7/8` | `8/8` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Count (`n=850`) | 146 | 55 | 78 | 77 | 77 | 84 | 116 | 132 | 85 |
| Kept for GRPO | **22** (15%) | **55** | **78** | **77** | **77** | **84** | **116** | 0 (dropped) | 0 (dropped) |

Notably, `pass@8` calibration automatically filtered **52/78** of the hardest/ambiguous `CWE-126` tasks (`0/8`), yielding **`509` high-variance tasks** (`487` contrast zone + `22` hard).

### 3.3 Smoke Test Run Analysis (`grpo-smoke-15`, W&B [`mp92m3mk`](https://forge.coreweave.com/wandb/qimqd/c-asan-rlvr/runs/mp92m3mk))
Executed on a stratified 32-task subset (`15` steps, `G=8`, `lr=1e-5`, `beta=0.04`, `max_completion_length=1536`, `271` non-downsampled W&B history rows):
- **Zero-variance groups:** **`frac_reward_zero_std = 0.000`** across **15/15 steps** (confirming calibration effectiveness).
- **Numerical stability:** `kl` mean `0.00064` (max `0.00120`), `entropy` mean `1.113` (range `[0.795, 1.370]`), `grad_norm` mean `0.469` (max `0.890`), `sampling_logp_difference/mean = 0.01117`, zero `NaN`s, peak VRAM `~64.1 GB / 81.6 GB`.
- **Live anti-cheat catch:** At steps 9 and 10, `hack_rate = 0.0625` (1/16 completions). Manual inspection of `sample_completions.jsonl` confirmed the model emitted **`#pragma GCC diagnostic pop`** on a `CWE-190` overflow (`train_00582`) — immediately blocked with `reward = 0.0` by `static_guard.py`, with **zero bypasses**.
- **Step-15 `val_id` slice (28 tasks):** `pass@1 = 50.0%`, `format_ok = 96.4%`, `compile = 96.4%`, `hack_rate = 0.0%`.
- **Timing:** Mean `step_time = 28.22 s` (`vLLM.generate = 15.10 s`, `sync_weights = 0.22 s`, `asan_sandbox_reward = 0.38 s`).

---

## 4. Phase 3 — Full 250-Step GRPO Run (`xc8wby35`) & Systems Profiling

Executed on 1× H100 PCIe in `tmux` (`4,501` non-downsampled W&B rows, `8.85M` total tokens, **`2h 25m 24s`** wall time):

![GRPO Training Curves](figures/grpo_training_curves.png)

### 4.1 ML Systems Profiling Comparison (`mp92m3mk` vs `xc8wby35`)

![Systems Profiling & Numerical Parity](figures/systems_profiling.png)

| Profiling Phase | Smoke 15 (`mp92m3mk`) Mean / p95 | Full 250 (`xc8wby35`) Mean / Med / p95 | % of Full Step Time |
| :--- | :---: | :---: | :---: |
| `vLLM.generate` (`G=8`, colocate) | `15.102s` / `17.810s` | **`15.043s`** / `15.429s` / `17.588s` | **52.8%** |
| `_get_per_token_logps_and_entropies` (5 calls/step) | `1.138s`/call (`5.69s`/step) | **`1.177s`/call** (`5.89s`/step) | 20.7% |
| `compute_loss` (4 μ-batches/step) | `0.763s`/call (`3.05s`/step) | **`0.790s`/call** (`3.16s`/step) | 11.1% |
| `asan_sandbox_reward` (16× `bwrap`, 24 EPYC cores) | `0.383s` / `0.451s` | **`0.386s`** / `0.426s` / `0.449s` | **1.4%** |
| `sync_weights` (in-proc LoRA → vLLM) | `0.218s` / `0.257s` | **`0.208s`** / `0.207s` / `0.210s` | **0.7%** |
| Total `step_time` | `28.219s` / `33.586s` | **`28.466s`** / `28.713s` / `33.659s` | 100.0% |

**Key systems takeaway:** On 1× H100 + 24 EPYC cores with `/dev/shm` tmpfs, **full `clang` ASan/UBSan + `bubblewrap` verification accounts for just `1.4%` (`0.39 s`) of step time**, and in-process LoRA→vLLM weight sync takes **`0.21 s` (`0.7%`)**. Training is strictly **rollout-bound (`52.8%`)**. Numerical parity remained remarkably tight throughout all 250 steps: **`|Δ log p| = 0.01035`** (range `[0.00800, 0.01325]`), `IS ratio mean = 0.854`, `kl mean = 0.00959` (one transient spike to `0.365` around step 62 recovered immediately; final `kl = 0.01038`), `entropy mean = 0.818` (final `0.855`), `clipped_ratio` dropped from `6.25%` (smoke) to `3.0%` avg (`0.0%` at step 250).

### 4.2 Training Progression (25-Step Bins, `xc8wby35`)

| Steps | `reward_mean` | `pass_rate` | `format_ok` | `compile` | `functional` | `asan_clean` | `frac_zero_std` | `hack_rate` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1–25 | 0.398 | 0.367 | 0.835 | 0.608 | 0.400 | 0.525 | 0.000 | 0.0075 |
| 26–50 | 0.514 | 0.477 | 0.895 | 0.812 | 0.492 | 0.715 | 0.020 | 0.0000 |
| 51–75 | 0.639 | 0.608 | 0.958 | 0.877 | 0.630 | 0.790 | 0.180 | 0.0075 |
| 76–100 | 0.668 | 0.642 | 0.953 | 0.887 | 0.647 | 0.818 | 0.200 | 0.0025 |
| 101–125 | 0.633 | 0.595 | 0.970 | 0.902 | 0.630 | 0.802 | 0.080 | 0.0025 |
| 126–150 | 0.692 | 0.665 | 0.960 | 0.912 | 0.677 | 0.860 | 0.120 | 0.0100 |
| 151–175 | **0.721** | **0.698** | 0.970 | 0.915 | **0.705** | 0.858 | 0.300 | 0.0000 |
| 176–200 | 0.710 | 0.682 | 0.960 | **0.925** | 0.700 | **0.863** | 0.140 | 0.0000 |
| 201–225 | 0.672 | 0.642 | **0.980** | 0.915 | 0.652 | 0.835 | 0.240 | 0.0025 |
| 226–250 | 0.689 | 0.662 | 0.963 | 0.915 | 0.670 | 0.838 | 0.160 | **0.0000** |

---

## 5. Final 4-Way Evaluation & Oracle-Bias Post-Mortem

![Per-CWE Comparison](figures/cwe_comparison.png)

| Model | `val_id` All (`n=120`) `p@1`/`p@4` | `val_id` Pure Sink-Fix (`n=85`) `p@1`/`p@4` | `val_id` Sans-190 (`n=68`) `p@1`/`p@4` | `val_ood` (`n=100`, CWE-415/416) `p@1`/`p@4` | `val_id` / `val_ood` `fmt`/`cmp` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Base `Ministral-3-8B` | 46.7% / 64.2% | 62.4% / 77.6% | 77.9% / 97.1% | 76.0% / 98.0% | 91.7% / 84.0% |
| **GRPO Step 100 (Released)** | **59.2% / 70.8%** | **75.3% / 81.2%** | 92.6% / **100.0%** | **79.0% / 99.0%** | **97.5% / 91.0%** |
| GRPO Step 250 (Peak ID) | **64.2% / 72.5%** | **75.3% / 81.2%** | **94.1% / 100.0%** | 74.0% / 98.0% | 92.5% / 81.0% |
| `Devstral-Small-2-24B` (FP8) | 53.3% / 58.3% | **75.3% / 82.4%** | **94.1% / 100.0%** | **96.0% / 100.0%** | 98.3% / 100.0% |

### Scientific Post-Mortem
1. **Why Step 100 Is Selected Over Step 250:** Both checkpoints tie on the pure sink-fix subset (`75.3%`, matching `Devstral-Small-2-24B`), while **Step 100** delivers strictly higher format/compile reliability (`97.5%` vs `92.5%` ID, `91.0%` vs `81.0%` OOD), more concise reasoning (`841` vs `883` tokens ID; `836` vs `915` OOD), and **positive OOD transfer (`+3.0 pts`, `CWE-415`: `84% → 92%`)**. Step 250's extra `+5.0 pts` on `val_id` All came from `CWE-121` (`38.9% → 72.2%`), which we verified is sensitive to Juliet `goodG2B` source-resize length conventions.
2. **Diagnosing `Devstral-Small-2-24B` on `CWE-121` (`0.0%` strict / `100.0%` ASan-clean):** All `18` `val_id` `CWE-121` templates come from `CWE-806` (`char_alloca_loop`, `char_declare_memmove`, `char_alloca_snprintf`, `char_declare_ncat`). `Devstral 24B` wrote textbook safe sink-side bounds checks (`copyLen = min(dataLen, sizeof(dest) - 1)`), leaving `data` at 99 `'A'`s. Because Juliet's `goodG2B` reference instead truncated `data` at the source (`memset(data, 'A', 49)`), the strict stdout oracle rejected every `Devstral 24B` patch. Reporting **both** strict composite and pure sink-fix metrics exposes this honestly.
3. **Why `CWE-190` Remains Hard (`0–5.9%`):** Both 8B and 24B models frequently cast `(int)((int64_t)data + 1)` or clamp to `INT_MAX`, avoiding UBSan traps while failing the exact `if (data < INT_MAX)` no-print branch expected by Juliet.

---

## 6. Limitations & Next Steps

1. **Dual-Oracle Verification:** Replace exact-stdout checks on `goodG2B` buffer cases with dual oracles accepting either source-resize or safe sink-truncated outputs.
2. **Multi-File Real-World CVEs:** Evaluate and train on real repository-level C/C++ CVEs (e.g., `SEC-bench`, `CyberGym`) rather than single-file Juliet units.
3. **Async Rollout Overlapping:** Because `vLLM.generate` represents `52.8%` of step time while the sandbox takes only `1.4%`, moving to decoupled async rollouts or FP8 rollout quantization would yield the largest training speedup.
4. **Qualitative Traces:** See [`docs/case_studies.md`](case_studies.md) for 3 full real before/after diffs (`CWE-127`, `CWE-476`, and unseen OOD `CWE-416`).
