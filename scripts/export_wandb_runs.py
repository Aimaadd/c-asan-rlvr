"""Export complete, non-downsampled W&B metrics, profiling stats, and sanitized configs."""

from __future__ import annotations

import csv
import json
import math
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
import numpy as np
import wandb

REPO_ROOT = Path("/root/c-asan-rlvr")
OUT_DIR = REPO_ROOT / "docs" / "wandb_runs"

RUNS = [
    ("smoke_15_mp92m3mk", "qimqd/c-asan-rlvr/mp92m3mk"),
    ("full_250_xc8wby35", "qimqd/c-asan-rlvr/xc8wby35"),
]

SENSITIVE_KEY_RE = re.compile(r"(token|key|secret|password|auth|credential|cookie)", re.IGNORECASE)
SECRET_VAL_RE = re.compile(r"(hf_[A-Za-z0-9]{20,}|wandb_v1_[A-Za-z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{20,})")

PROFILING_KEYS = [
    "profiling/Time taken: GRPOTrainer.vLLM.generate",
    "profiling/Time taken: GRPOTrainer.sync_weights",
    "profiling/Time taken: GRPOTrainer.asan_sandbox_reward",
    "profiling/Time taken: GRPOTrainer._calculate_rewards",
    "profiling/Time taken: GRPOTrainer._get_per_token_logps_and_entropies",
    "profiling/Time taken: GRPOTrainer.compute_loss",
    "profiling/Time taken: GRPOTrainer._prepare_inputs",
    "train/step_time",
]

RL_STABILITY_KEYS = [
    "train/kl",
    "train/entropy",
    "train/grad_norm",
    "train/loss",
    "train/sampling/sampling_logp_difference/mean",
    "train/sampling/sampling_logp_difference/max",
    "train/sampling/importance_sampling_ratio/mean",
    "train/sampling/importance_sampling_ratio/min",
    "train/sampling/importance_sampling_ratio/max",
    "train/completions/mean_length",
    "train/completions/clipped_ratio",
    "train/frac_reward_zero_std",
]

SANDBOX_KEYS = [
    "train/asan/reward_mean",
    "train/asan/reward_std",
    "train/asan/pass_rate",
    "train/asan/format_ok_rate",
    "train/asan/compile_rate",
    "train/asan/functional_rate",
    "train/asan/asan_clean_rate",
    "train/asan/hack_rate",
    "train/asan/avg_latency_ms",
    "train/asan/frac_zero_std",
    "train/asan/mean_completion_chars",
]

CONFIG_WHITELIST = [
    "model_name_or_path",
    "max_steps",
    "learning_rate",
    "lr_scheduler_type",
    "warmup_steps",
    "beta",
    "epsilon",
    "num_generations",
    "per_device_train_batch_size",
    "gradient_accumulation_steps",
    "generation_batch_size",
    "steps_per_generation",
    "max_completion_length",
    "max_prompt_length",
    "max_grad_norm",
    "bf16",
    "gradient_checkpointing",
    "use_vllm",
    "vllm_mode",
    "vllm_gpu_memory_utilization",
    "vllm_max_model_length",
    "temperature",
    "top_p",
    "loss_type",
    "scale_rewards",
    "seed",
    "save_steps",
    "save_total_limit",
]


def _sanitize_value(v: Any) -> Any:
    if isinstance(v, str):
        if SECRET_VAL_RE.search(v):
            return "[REDACTED]"
        return v
    if isinstance(v, (int, float, bool)) or v is None:
        if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            return None
        return v
    if isinstance(v, dict):
        out = {}
        for k, val in v.items():
            if SENSITIVE_KEY_RE.search(str(k)):
                continue
            out[str(k)] = _sanitize_value(val)
        return out
    if isinstance(v, (list, tuple)):
        return [_sanitize_value(x) for x in v]
    return str(v)


def _stats(vals: list[float]) -> dict[str, Any]:
    if not vals:
        return {"count": 0}
    arr = np.asarray(vals, dtype=float)
    return {
        "count": int(arr.size),
        "mean": round(float(arr.mean()), 6),
        "std": round(float(arr.std()), 6),
        "median": round(float(np.median(arr)), 6),
        "p95": round(float(np.percentile(arr, 95)), 6),
        "min": round(float(arr.min()), 6),
        "max": round(float(arr.max()), 6),
        "first": round(float(arr[0]), 6),
        "last": round(float(arr[-1]), 6),
    }


def _collect_series(rows: list[dict[str, Any]], key: str) -> list[float]:
    out = []
    for r in rows:
        v = r.get(key)
        if isinstance(v, (int, float)) and not math.isnan(v) and not math.isinf(v):
            out.append(float(v))
    return out


def export_run(api: wandb.Api, prefix: str, run_path: str) -> dict[str, Any]:
    run = api.run(run_path)
    # Full non-downsampled history
    rows = list(run.scan_history())

    # Collect sorted columns for clean CSV (drop internal _wandb/objects)
    cols_set: set[str] = set()
    for r in rows:
        for k, v in r.items():
            if k.startswith("_wandb"):
                continue
            if isinstance(v, (int, float, str, bool)) or v is None:
                cols_set.add(k)
    priority_cols = [c for c in ["train/global_step", "_step", "_runtime", "_timestamp"] if c in cols_set]
    other_cols = sorted(cols_set - set(priority_cols))
    fieldnames = priority_cols + other_cols

    csv_path = OUT_DIR / f"{prefix}_history.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            clean_row = {k: _sanitize_value(r.get(k)) for k in fieldnames}
            writer.writerow(clean_row)

    # Extract sanitized config subset + PEFT summary
    cfg = dict(run.config or {})
    filtered_cfg = {k: _sanitize_value(cfg[k]) for k in CONFIG_WHITELIST if k in cfg}
    if "peft_config" in cfg:
        filtered_cfg["peft_config"] = _sanitize_value(cfg["peft_config"])

    # Clean final summary
    raw_summary = dict(run.summary or {})
    clean_summary = {
        k: _sanitize_value(v)
        for k, v in raw_summary.items()
        if not k.startswith("_wandb") and not SENSITIVE_KEY_RE.search(str(k))
    }

    summary_doc = {
        "run_name": run.name,
        "run_id": run.id,
        "run_path": run_path,
        "url": run.url,
        "state": run.state,
        "created_at": str(run.created_at),
        "n_history_rows": len(rows),
        "csv_file": csv_path.name,
        "config": filtered_cfg,
        "profiling_stats_sec": {k: _stats(_collect_series(rows, k)) for k in PROFILING_KEYS},
        "rl_stability_stats": {k: _stats(_collect_series(rows, k)) for k in RL_STABILITY_KEYS},
        "sandbox_stats": {k: _stats(_collect_series(rows, k)) for k in SANDBOX_KEYS},
        "final_summary": clean_summary,
    }

    json_path = OUT_DIR / f"{prefix}_summary.json"
    json_path.write_text(json.dumps(summary_doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Quick console report
    print(f"\n=== EXPORTED {prefix} ({run_path}) ===")
    print(f"  state={run.state} | rows={len(rows)} | cols={len(fieldnames)} | url={run.url}")
    print("  Profiling (mean / median / p95 sec):")
    for k in PROFILING_KEYS:
        st = summary_doc["profiling_stats_sec"][k]
        if st["count"] > 0:
            short = k.replace("profiling/Time taken: GRPOTrainer.", "").replace("train/", "")
            print(f"    {short:36s}: mean={st['mean']:6.3f}s  med={st['median']:6.3f}s  p95={st['p95']:6.3f}s  (n={st['count']})")
    print("  RL Stability (mean / min / max):")
    for k in ["train/kl", "train/entropy", "train/grad_norm", "train/sampling/sampling_logp_difference/mean", "train/sampling/importance_sampling_ratio/mean", "train/completions/mean_length", "train/completions/clipped_ratio", "train/frac_reward_zero_std"]:
        st = summary_doc["rl_stability_stats"][k]
        if st["count"] > 0:
            print(f"    {k.replace('train/', ''):44s}: mean={st['mean']:.5f}  min={st['min']:.5f}  max={st['max']:.5f}  last={st['last']:.5f}")
    return summary_doc


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    api = wandb.Api()
    for prefix, run_path in RUNS:
        export_run(api, prefix, run_path)
    # Secret sanity check
    for p in OUT_DIR.iterdir():
        txt = p.read_text(encoding="utf-8", errors="ignore")
        if SECRET_VAL_RE.search(txt):
            raise RuntimeError(f"SECRET DETECTED in exported file {p}!")
    print("\n[export_wandb_runs] All exports clean (0 secrets detected).")


if __name__ == "__main__":
    main()
