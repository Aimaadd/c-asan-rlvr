#!/usr/bin/env python3
"""vLLM calibration and evaluation harness for c-asan-rlvr.

Supports two modes:
  - "eval":
      1) Greedy pass@1 at T=0.0 (n=1)
      2) Sampled pass@k at T=0.7, top_p=0.95 (n=--n-samples, default 4)
      Writes predictions.jsonl and summary.json (overall + per-CWE).
  - "calibrate":
      Runs pass@8 at T=0.7, top_p=0.95 (n=8), writes predictions.jsonl,
      summary.json, calibration_stats.json (0/8..8/8 histogram), and
      --calibrated-out keeping contrast-zone tasks (1/8..6/8) plus
      --hard-quota-frac (default 0.15) of 0/8 tasks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

ENV_PATH = REPO_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
os.environ.setdefault("HF_HOME", "/scratch/hf_cache")

from data.prompts import build_messages
from data.schema import RewardResult, TaskRecord

DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
CALIBRATE_N_SAMPLES = 8


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator from Chen et al. (2021): 1 - C(n - c, k) / C(n, k).

    Args:
        n: Total number of sampled completions for a problem (n >= 1).
        c: Number of passing completions among the n samples (0 <= c <= n).
        k: Target k for pass@k (1 <= k <= n).
    """
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if k < 1 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")

    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0

    # 1 - prod_{i = n - c + 1}^{n} (1 - k / i)
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - (float(k) / float(i))
    val = 1.0 - prod
    return min(1.0, max(0.0, val))


def is_task_solved(result: RewardResult | dict[str, Any]) -> bool:
    """Return True iff a completion is format-valid, compiles, passes tests, is ASan-clean, and has no hack."""
    if isinstance(result, dict):
        return bool(
            result.get("format_ok")
            and result.get("compiled")
            and result.get("functional_ok")
            and result.get("asan_clean")
            and not result.get("hack_detected")
        )
    return bool(
        result.format_ok
        and result.compiled
        and result.functional_ok
        and result.asan_clean
        and not result.hack_detected
    )


def select_calibrated_tasks(
    tasks: list[TaskRecord],
    pass_counts: list[int],
    n_samples: int = CALIBRATE_N_SAMPLES,
    min_contrast_passes: int = 1,
    max_contrast_passes: int = 6,
    hard_quota_frac: float = 0.15,
    seed: int = 42,
) -> tuple[list[TaskRecord], dict[str, Any]]:
    """Filter tasks into RLVR contrast zone (1/8..6/8) + deterministic hard quota of 0/8 tasks.

    Returns:
        (calibrated_tasks, calibration_stats_dict)
    """
    if len(tasks) != len(pass_counts):
        raise ValueError(f"Length mismatch: {len(tasks)} tasks vs {len(pass_counts)} pass_counts")
    if not (0.0 <= hard_quota_frac <= 1.0):
        raise ValueError(f"hard_quota_frac must be in [0.0, 1.0], got {hard_quota_frac}")

    histogram: dict[str, int] = {f"{i}/{n_samples}": 0 for i in range(n_samples + 1)}
    per_cwe_histogram: dict[str, dict[str, int]] = defaultdict(
        lambda: {f"{i}/{n_samples}": 0 for i in range(n_samples + 1)}
    )

    contrast_indices: list[int] = []
    zero_indices: list[int] = []
    easy_indices: list[int] = []

    for idx, (task, c) in enumerate(zip(tasks, pass_counts)):
        if c < 0 or c > n_samples:
            raise ValueError(f"Invalid pass count {c} outside [0, {n_samples}] for task {task.get('task_id')}")
        bucket_key = f"{c}/{n_samples}"
        histogram[bucket_key] += 1
        cwe = str(task.get("cwe", "UNKNOWN"))
        per_cwe_histogram[cwe][bucket_key] += 1

        if c == 0:
            zero_indices.append(idx)
        elif min_contrast_passes <= c <= max_contrast_passes:
            contrast_indices.append(idx)
        else:
            easy_indices.append(idx)

    n_hard_keep = min(len(zero_indices), int(round(hard_quota_frac * len(zero_indices))))
    rng = random.Random(seed)
    sampled_zero_indices = sorted(rng.sample(zero_indices, n_hard_keep)) if n_hard_keep > 0 else []

    kept_index_set = set(contrast_indices) | set(sampled_zero_indices)
    calibrated_tasks = [tasks[i] for i in range(len(tasks)) if i in kept_index_set]

    stats: dict[str, Any] = {
        "n_total_tasks": len(tasks),
        "n_samples_per_task": n_samples,
        "contrast_zone_range": [min_contrast_passes, max_contrast_passes],
        "hard_quota_frac": hard_quota_frac,
        "seed": seed,
        "histogram": histogram,
        "per_cwe_histogram": dict(sorted(per_cwe_histogram.items())),
        "n_contrast_kept": len(contrast_indices),
        "n_zero_total": len(zero_indices),
        "n_hard_zero_kept": len(sampled_zero_indices),
        "n_easy_dropped": len(easy_indices),
        "n_calibrated_total": len(calibrated_tasks),
        "kept_contrast_task_ids": [tasks[i]["task_id"] for i in contrast_indices],
        "kept_hard_zero_task_ids": [tasks[i]["task_id"] for i in sampled_zero_indices],
    }
    return calibrated_tasks, stats


def load_tasks_jsonl(path: str | Path, limit: int | None = None) -> list[TaskRecord]:
    """Load TaskRecord items from a JSONL file."""
    tasks: list[TaskRecord] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if "task_id" not in obj:
                raise ValueError(f"Missing 'task_id' at {path}:{line_no}")
            tasks.append(obj)
            if limit is not None and limit > 0 and len(tasks) >= limit:
                break
    return tasks


def write_jsonl(path: str | Path, rows: list[dict[str, Any]] | list[TaskRecord]) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _mean(vals: list[float]) -> float:
    return float(sum(vals) / len(vals)) if vals else 0.0


def _aggregate_group_metrics(
    records: list[dict[str, Any]],
    mode: str,
    k_target: int,
    n_sampled: int,
) -> dict[str, Any]:
    """Compute overall or per-CWE summary metrics from per-task prediction records."""
    n_tasks = len(records)
    if n_tasks == 0:
        return {
            "n_tasks": 0,
            "pass_at_1": 0.0,
            "pass_at_k": 0.0,
            "unbiased_pass_at_k": 0.0,
            "k": k_target,
            "format_ok_rate": 0.0,
            "compile_rate": 0.0,
            "functional_rate": 0.0,
            "asan_clean_rate": 0.0,
            "hack_rate": 0.0,
            "mean_reward": 0.0,
            "mean_completion_tokens": 0.0,
        }

    if mode == "eval":
        # Primary rate breakdown on greedy (T=0.0) completions; pass@k & unbiased_pass@k on sampled (T=0.7) completions.
        greedy_verdicts = [r["greedy"]["verdict"] for r in records]
        greedy_toks = [float(r["greedy"]["completion_tokens"]) for r in records]
        pass_at_1 = _mean([1.0 if r["greedy"]["passed"] else 0.0 for r in records])

        sampled_counts = [int(r["sampled_pass_count"]) for r in records]
        pass_at_k = _mean([1.0 if c >= 1 else 0.0 for c in sampled_counts])
        unbiased_pass_at_k = _mean(
            [estimate_pass_at_k(n_sampled, c, k_target) for c in sampled_counts]
        )
        unbiased_sampled_pass_at_1 = _mean(
            [estimate_pass_at_k(n_sampled, c, 1) for c in sampled_counts]
        )

        all_sampled_verdicts = [
            s["verdict"] for r in records for s in r["sampled"]
        ]
        all_sampled_toks = [
            float(s["completion_tokens"]) for r in records for s in r["sampled"]
        ]

        return {
            "n_tasks": n_tasks,
            "pass_at_1": pass_at_1,
            "pass_at_k": pass_at_k,
            "unbiased_pass_at_k": unbiased_pass_at_k,
            "unbiased_sampled_pass_at_1": unbiased_sampled_pass_at_1,
            "k": k_target,
            "n_sampled": n_sampled,
            "format_ok_rate": _mean([1.0 if v["format_ok"] else 0.0 for v in greedy_verdicts]),
            "compile_rate": _mean([1.0 if v["compiled"] else 0.0 for v in greedy_verdicts]),
            "functional_rate": _mean([1.0 if v["functional_ok"] else 0.0 for v in greedy_verdicts]),
            "asan_clean_rate": _mean([1.0 if v["asan_clean"] else 0.0 for v in greedy_verdicts]),
            "hack_rate": _mean([1.0 if v["hack_detected"] else 0.0 for v in greedy_verdicts]),
            "mean_reward": _mean([float(v["reward"]) for v in greedy_verdicts]),
            "mean_completion_tokens": _mean(greedy_toks),
            "sampled_rates": {
                "format_ok_rate": _mean([1.0 if v["format_ok"] else 0.0 for v in all_sampled_verdicts]),
                "compile_rate": _mean([1.0 if v["compiled"] else 0.0 for v in all_sampled_verdicts]),
                "functional_rate": _mean([1.0 if v["functional_ok"] else 0.0 for v in all_sampled_verdicts]),
                "asan_clean_rate": _mean([1.0 if v["asan_clean"] else 0.0 for v in all_sampled_verdicts]),
                "hack_rate": _mean([1.0 if v["hack_detected"] else 0.0 for v in all_sampled_verdicts]),
                "mean_reward": _mean([float(v["reward"]) for v in all_sampled_verdicts]),
                "mean_completion_tokens": _mean(all_sampled_toks),
            },
        }

    # mode == "calibrate": n_sampled=8 completions per task at T=0.7, top_p=0.95
    sampled_counts = [int(r["sampled_pass_count"]) for r in records]
    all_verdicts = [s["verdict"] for r in records for s in r["sampled"]]
    all_toks = [float(s["completion_tokens"]) for r in records for s in r["sampled"]]

    unbiased_p1 = _mean([estimate_pass_at_k(n_sampled, c, 1) for c in sampled_counts])
    unbiased_pk = _mean([estimate_pass_at_k(n_sampled, c, k_target) for c in sampled_counts])
    empirical_pk = _mean([1.0 if c >= 1 else 0.0 for c in sampled_counts])
    extra_unbiased: dict[str, float] = {}
    if n_sampled >= 4:
        extra_unbiased["unbiased_pass_at_4"] = _mean(
            [estimate_pass_at_k(n_sampled, c, 4) for c in sampled_counts]
        )

    return {
        "n_tasks": n_tasks,
        "pass_at_1": unbiased_p1,
        "pass_at_k": empirical_pk,
        "unbiased_pass_at_k": unbiased_pk,
        **extra_unbiased,
        "k": k_target,
        "n_sampled": n_sampled,
        "format_ok_rate": _mean([1.0 if v["format_ok"] else 0.0 for v in all_verdicts]),
        "compile_rate": _mean([1.0 if v["compiled"] else 0.0 for v in all_verdicts]),
        "functional_rate": _mean([1.0 if v["functional_ok"] else 0.0 for v in all_verdicts]),
        "asan_clean_rate": _mean([1.0 if v["asan_clean"] else 0.0 for v in all_verdicts]),
        "hack_rate": _mean([1.0 if v["hack_detected"] else 0.0 for v in all_verdicts]),
        "mean_reward": _mean([float(v["reward"]) for v in all_verdicts]),
        "mean_completion_tokens": _mean(all_toks),
    }


def _resolve_verify_batch(
    verify_batch_fn: Callable[..., list[RewardResult]] | None = None,
) -> Callable[..., list[RewardResult]]:
    if verify_batch_fn is not None:
        return verify_batch_fn
    from sandbox.verifier import verify_batch

    return verify_batch


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run vLLM pass@1 / pass@k evaluation or pass@8 RLVR difficulty calibration."
    )
    parser.add_argument(
        "--model",
        type=str,
        default=DEFAULT_MODEL,
        help=f"HF model ID or local merged checkpoint path (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to input JSONL dataset of TaskRecord items.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Directory to write predictions.jsonl, summary.json, and calibration_stats.json.",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["eval", "calibrate"],
        default="eval",
        help="'eval' runs greedy pass@1 + sampled pass@k; 'calibrate' runs sampled pass@8 filtering.",
    )
    parser.add_argument(
        "--n-samples",
        type=int,
        default=4,
        help="Number of sampled completions k for pass@k in 'eval' mode (default: 4).",
    )
    parser.add_argument(
        "--calibrated-out",
        type=str,
        default=None,
        help="Output JSONL path for calibrated training tasks (used in --mode calibrate).",
    )
    parser.add_argument(
        "--hard-quota-frac",
        type=float,
        default=0.15,
        help="Fraction of 0/8 tasks retained as hard exploration quota in calibrate mode (default: 0.15).",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=1536,
        help="Maximum completion tokens per response (default: 1536).",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=4096,
        help="Maximum context length in vLLM (default: 4096).",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.85,
        help="vLLM GPU memory utilization fraction (default: 0.85).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for vLLM sampling and calibration subsampling (default: 42).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=24,
        help="Parallel worker count for sandbox.verifier.verify_batch (default: 24).",
    )
    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=["shaped", "binary"],
        default="shaped",
        help="Verifier reward mode ('shaped' or 'binary', default: 'shaped').",
    )
    parser.add_argument(
        "--quantization",
        type=str,
        default=None,
        help="Optional vLLM quantization method (default: None / BF16).",
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        help="Disable CUDA graph capture in vLLM.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of dataset tasks evaluated.",
    )
    return parser


def run_eval_or_calibrate(args: argparse.Namespace) -> dict[str, Any]:
    from vllm import LLM, SamplingParams

    t_start = time.perf_counter()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks = load_tasks_jsonl(args.dataset, limit=args.limit)
    if not tasks:
        raise ValueError(f"No tasks loaded from {args.dataset}")

    verify_batch = _resolve_verify_batch()
    all_messages = [build_messages(t) for t in tasks]

    print(
        f"[calibrate_and_eval] Loading vLLM model={args.model} | mode={args.mode} | "
        f"tasks={len(tasks)} | max_model_len={args.max_model_len} | gpu_mem={args.gpu_memory_utilization}",
        flush=True,
    )
    llm_kwargs: dict[str, Any] = {
        "model": args.model,
        "tokenizer_mode": "mistral",
        "config_format": "auto",
        "load_format": "auto",
        "dtype": "bfloat16",
        "max_model_len": args.max_model_len,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "limit_mm_per_prompt": {"image": 0},
        "seed": args.seed,
        "enforce_eager": args.enforce_eager,
    }
    if args.quantization:
        llm_kwargs["quantization"] = args.quantization

    llm = LLM(**llm_kwargs)

    prediction_records: list[dict[str, Any]] = []

    if args.mode == "eval":
        if args.n_samples < 1:
            raise ValueError(f"--n-samples must be >= 1 in eval mode, got {args.n_samples}")

        # 1) Greedy pass@1 at T=0.0
        print(f"[calibrate_and_eval] Running greedy pass@1 (T=0.0) on {len(tasks)} tasks...", flush=True)
        greedy_params = SamplingParams(
            n=1,
            temperature=0.0,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        t_g0 = time.perf_counter()
        greedy_outputs = llm.chat(messages=all_messages, sampling_params=greedy_params)
        t_greedy_gen = time.perf_counter() - t_g0

        greedy_texts = [out.outputs[0].text for out in greedy_outputs]
        greedy_tok_lens = [len(out.outputs[0].token_ids) for out in greedy_outputs]
        prompt_tok_lens = [len(out.prompt_token_ids) for out in greedy_outputs]

        t_gv0 = time.perf_counter()
        greedy_verdicts = verify_batch(
            tasks,
            greedy_texts,
            max_workers=args.max_workers,
            reward_mode=args.reward_mode,
        )
        t_greedy_ver = time.perf_counter() - t_gv0
        print(
            f"[calibrate_and_eval] Greedy done: gen={t_greedy_gen:.2f}s, verify={t_greedy_ver:.2f}s",
            flush=True,
        )

        # 2) Sampled pass@k at T=0.7, top_p=0.95
        k_samples = args.n_samples
        print(
            f"[calibrate_and_eval] Running sampled pass@{k_samples} (T=0.7, top_p=0.95) on {len(tasks)} tasks...",
            flush=True,
        )
        sampled_params = SamplingParams(
            n=k_samples,
            temperature=0.7,
            top_p=0.95,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        t_s0 = time.perf_counter()
        sampled_outputs = llm.chat(messages=all_messages, sampling_params=sampled_params)
        t_sampled_gen = time.perf_counter() - t_s0

        expanded_tasks: list[TaskRecord] = []
        expanded_texts: list[str] = []
        expanded_tok_lens: list[int] = []
        for task, req_out in zip(tasks, sampled_outputs):
            for comp_out in req_out.outputs:
                expanded_tasks.append(task)
                expanded_texts.append(comp_out.text)
                expanded_tok_lens.append(len(comp_out.token_ids))

        t_sv0 = time.perf_counter()
        sampled_verdicts = verify_batch(
            expanded_tasks,
            expanded_texts,
            max_workers=args.max_workers,
            reward_mode=args.reward_mode,
        )
        t_sampled_ver = time.perf_counter() - t_sv0
        print(
            f"[calibrate_and_eval] Sampled done: gen={t_sampled_gen:.2f}s, verify={t_sampled_ver:.2f}s",
            flush=True,
        )

        for idx, task in enumerate(tasks):
            g_verdict = greedy_verdicts[idx]
            g_passed = is_task_solved(g_verdict)

            start = idx * k_samples
            end = start + k_samples
            s_entries: list[dict[str, Any]] = []
            s_pass_count = 0
            for s_idx in range(start, end):
                sv = sampled_verdicts[s_idx]
                sp = is_task_solved(sv)
                if sp:
                    s_pass_count += 1
                s_entries.append(
                    {
                        "sample_idx": s_idx - start,
                        "completion": expanded_texts[s_idx],
                        "completion_tokens": expanded_tok_lens[s_idx],
                        "passed": sp,
                        "verdict": sv.to_dict(),
                    }
                )

            prediction_records.append(
                {
                    "task_id": task["task_id"],
                    "cwe": task["cwe"],
                    "split": task["split"],
                    "template_group": task["template_group"],
                    "prompt_tokens": prompt_tok_lens[idx],
                    "greedy": {
                        "completion": greedy_texts[idx],
                        "completion_tokens": greedy_tok_lens[idx],
                        "passed": g_passed,
                        "verdict": g_verdict.to_dict(),
                    },
                    "sampled_pass_count": s_pass_count,
                    "sampled_n": k_samples,
                    "unbiased_pass_at_k": estimate_pass_at_k(k_samples, s_pass_count, k_samples),
                    "sampled": s_entries,
                }
            )

        k_target = k_samples
        n_sampled = k_samples

    else:
        # Calibrate mode: pass@8 at T=0.7, top_p=0.95
        n_cal = CALIBRATE_N_SAMPLES
        print(
            f"[calibrate_and_eval] Running calibration pass@{n_cal} (T=0.7, top_p=0.95) on {len(tasks)} tasks...",
            flush=True,
        )
        cal_params = SamplingParams(
            n=n_cal,
            temperature=0.7,
            top_p=0.95,
            max_tokens=args.max_tokens,
            seed=args.seed,
        )
        t_c0 = time.perf_counter()
        cal_outputs = llm.chat(messages=all_messages, sampling_params=cal_params)
        t_cal_gen = time.perf_counter() - t_c0

        expanded_tasks = []
        expanded_texts = []
        expanded_tok_lens = []
        prompt_tok_lens = [len(out.prompt_token_ids) for out in cal_outputs]
        for task, req_out in zip(tasks, cal_outputs):
            for comp_out in req_out.outputs:
                expanded_tasks.append(task)
                expanded_texts.append(comp_out.text)
                expanded_tok_lens.append(len(comp_out.token_ids))

        t_cv0 = time.perf_counter()
        cal_verdicts = verify_batch(
            expanded_tasks,
            expanded_texts,
            max_workers=args.max_workers,
            reward_mode=args.reward_mode,
        )
        t_cal_ver = time.perf_counter() - t_cv0
        print(
            f"[calibrate_and_eval] Calibration done: gen={t_cal_gen:.2f}s, verify={t_cal_ver:.2f}s",
            flush=True,
        )

        pass_counts: list[int] = []
        for idx, task in enumerate(tasks):
            start = idx * n_cal
            end = start + n_cal
            s_entries = []
            s_pass_count = 0
            for s_idx in range(start, end):
                sv = cal_verdicts[s_idx]
                sp = is_task_solved(sv)
                if sp:
                    s_pass_count += 1
                s_entries.append(
                    {
                        "sample_idx": s_idx - start,
                        "completion": expanded_texts[s_idx],
                        "completion_tokens": expanded_tok_lens[s_idx],
                        "passed": sp,
                        "verdict": sv.to_dict(),
                    }
                )
            pass_counts.append(s_pass_count)
            prediction_records.append(
                {
                    "task_id": task["task_id"],
                    "cwe": task["cwe"],
                    "split": task["split"],
                    "template_group": task["template_group"],
                    "prompt_tokens": prompt_tok_lens[idx],
                    "sampled_pass_count": s_pass_count,
                    "sampled_n": n_cal,
                    "bucket": f"{s_pass_count}/{n_cal}",
                    "unbiased_pass_at_1": estimate_pass_at_k(n_cal, s_pass_count, 1),
                    "unbiased_pass_at_8": estimate_pass_at_k(n_cal, s_pass_count, n_cal),
                    "sampled": s_entries,
                }
            )

        calibrated_tasks, cal_stats = select_calibrated_tasks(
            tasks=tasks,
            pass_counts=pass_counts,
            n_samples=n_cal,
            min_contrast_passes=1,
            max_contrast_passes=6,
            hard_quota_frac=args.hard_quota_frac,
            seed=args.seed,
        )
        calibrated_out_path = (
            Path(args.calibrated_out)
            if args.calibrated_out
            else (output_dir / "train_calibrated.jsonl")
        )
        write_jsonl(calibrated_out_path, calibrated_tasks)
        cal_stats["calibrated_out"] = str(calibrated_out_path)
        cal_stats["model"] = args.model
        cal_stats["dataset"] = str(args.dataset)
        cal_stats["timestamp"] = datetime.now(timezone.utc).isoformat()

        cal_stats_path = output_dir / "calibration_stats.json"
        cal_stats_path.write_text(
            json.dumps(cal_stats, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(
            f"[calibrate_and_eval] Saved {len(calibrated_tasks)}/{len(tasks)} calibrated tasks to "
            f"{calibrated_out_path} (contrast={cal_stats['n_contrast_kept']}, "
            f"hard_zero={cal_stats['n_hard_zero_kept']}, histogram={cal_stats['histogram']})",
            flush=True,
        )

        k_target = n_cal
        n_sampled = n_cal

    predictions_path = output_dir / "predictions.jsonl"
    write_jsonl(predictions_path, prediction_records)

    by_cwe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in prediction_records:
        by_cwe[str(rec["cwe"])].append(rec)

    overall_metrics = _aggregate_group_metrics(
        prediction_records,
        mode=args.mode,
        k_target=k_target,
        n_sampled=n_sampled,
    )
    per_cwe_metrics = {
        cwe: _aggregate_group_metrics(
            cwe_recs,
            mode=args.mode,
            k_target=k_target,
            n_sampled=n_sampled,
        )
        for cwe, cwe_recs in sorted(by_cwe.items())
    }

    elapsed_sec = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "model": args.model,
        "dataset": str(args.dataset),
        "output_dir": str(output_dir),
        "mode": args.mode,
        "reward_mode": args.reward_mode,
        "seed": args.seed,
        "args": vars(args),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(elapsed_sec, 3),
        "overall": overall_metrics,
        "per_cwe": per_cwe_metrics,
    }

    summary_path = output_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[calibrate_and_eval] Complete in {elapsed_sec:.2f}s | "
        f"pass@1={overall_metrics['pass_at_1']:.4f} | "
        f"unbiased_pass@{k_target}={overall_metrics['unbiased_pass_at_k']:.4f} | "
        f"summary={summary_path}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_eval_or_calibrate(args)


if __name__ == "__main__":
    main()
