---
license: cc0-1.0
language:
- en
task_categories:
- text-generation
tags:
- rlvr
- grpo
- c
- memory-safety
- asan
- ubsan
- juliet
- code-repair
size_categories:
- 1K<n<10K
---

# `c-asan-rlvr-bench` — Verifiable C Memory-Safety Repair Benchmark (ASan/UBSan)

A sanitized, execution-verified C memory-safety repair dataset built from the public-domain **NIST/SAMATE Juliet Test Suite 1.3** (via `Hufffman/Adjusted-Juliet-Test-Suite`) for **Reinforcement Learning with Verifiable Rewards (RLVR / GRPO)** and reproducible model evaluation.

## Attribution & License

- **Upstream source:** NIST/SAMATE Juliet Test Suite 1.3 (public domain, U.S. Government work) distributed via `Hufffman/Adjusted-Juliet-Test-Suite`.
- **Sanitization & harness generation:** This derivative benchmark is released under **CC0-1.0** (public domain dedication).

## Dataset Splits & Statistics

All splits are partitioned strictly at the **`template_group`** level (`<cwe>_<base_pattern>` with flow-variant suffixes stripped) so zero vulnerability templates overlap across `train`, `val_id`, and `val_ood`.

| Split | Tasks | Unique `template_group`s | CWEs Covered | Avg `buggy_code` chars | Avg `asan_report` chars |
| :--- | :---: | :---: | :--- | :---: | :---: |
| `train` | **850** | 75 | `CWE-121` (145), `122` (145), `126` (78), `127` (145), `190` (76), `401` (145), `476` (116) | 1,298.4 | 1,078.4 |
| `train_calibrated` | **509** | 73 | Subset of `train` after `Ministral-3-8B` `pass@8` calibration (`487` in `1/8..6/8` + `22` hard `0/8`) | — | — |
| `val_id` | **120** | 23 | Unseen templates of the 7 train CWEs (`17–18` per CWE) | 1,301.8 | 1,071.8 |
| `val_ood` | **100** | 10 | **Held-out CWEs never seen at train time:** `CWE-415` (50, Double Free), `CWE-416` (50, Use-After-Free) | 1,316.2 | 2,117.6 |

## Anti-Leakage & Verification Protocol

1. **Full Sanitization:** All C comments removed; `std_testcase.h`, `printLine`, `twoIntsStruct`, `CWE*`, `bad*`, `good*`, `sink`, `G2B`/`B2G`, and Juliet identifiers replaced with identical neutral symbols (`process_item`, `handle_data`, `IntPair`, `log_str`, etc.); formatted with `clang-format --style=LLVM`.
2. **Zero-Leakage Audit:** Automated check enforces **0 occurrences** (case-insensitive) of `cwe`, `flaw`, `fix`, `bad`, `good`, `juliet`, `sink`, `potentialflaw`, `incidental`, `g2b`, `b2g`, `omitted`, `testcase`, `printline`, `printintline` across `buggy_code`, `entry_signature`, and `asan_report`.
3. **Runtime Determinism & Anti-Triviality:** Compiled with `clang -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Werror=implicit-function-declaration` and executed under `ASAN_OPTIONS=detect_leaks=1:abort_on_error=1:halt_on_error=1:symbolize=1:hard_rss_limit_mb=512`, `UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`, `LSAN_OPTIONS=exitcode=23`. Tasks are kept only if:
   - `buggy_code` crashes deterministically twice under ASan/UBSan/LSan;
   - `reference_patch_code` exits `0` with zero sanitizer errors and passes static anti-cheat checks;
   - `expected_stdout` is non-empty and an empty stub fails the oracle.
4. **Dual-Buffer Filtering:** Ambiguous `buf_a`/`buf_b` source-swap cases were filtered out (`filtered_dual_buf_swap`), reducing 3,461 initial candidates to 2,443 clean verified candidates before stratified sampling.

## Schema (`TaskRecord`)

| Field | Type | Description |
| :--- | :---: | :--- |
| `task_id` | `string` | Unique identifier (`train_00000`, `val_id_00000`, `val_ood_00000`) |
| `cwe` | `string` | Internal evaluation metadata (NEVER placed in model prompt) |
| `template_group` | `string` | Vulnerability template family ID used for zero-leakage splitting |
| `split` | `string` | `"train"`, `"val_id"`, or `"val_ood"` |
| `buggy_code` | `string` | Sanitized standalone C source (`module.c`) |
| `asan_report` | `string` | Real sanitized ASan/UBSan/LSan trace captured on `buggy_code` |
| `test_harness` | `string` | Hidden C driver (`harness.c`) compiled against candidate patch |
| `entry_signature` | `string` | Required C entry-point signature |
| `expected_stdout` | `string` | Exact stdout oracle from `reference_patch_code` |
| `expected_exit_code` | `int` | Expected exit code (`0`) |
| `reference_patch_code` | `string` | Verified reference C patch (never exposed during generation) |

## Known Limitations

- **`CWE-121` (`CWE-806`) & `CWE-126` (`malloc_char_loop`):** A subset uses Juliet `goodG2B` source-resize reference patches (`memset(data, 'A', 49)` / `malloc(100)`), where a valid sink-side bounds check remains ASan-clean but differs in `expected_stdout`. Evaluations should report both strict composite `pass@1` and the pure sink-fix subset (`CWE-122, 127, 190, 401, 476`, `n=85`) + `asan_clean` rate.
- **Synthetic Single-File Scope:** Benchmarks single-file C modules with deterministic harnesses rather than multi-file production CVEs.
