"""Generate 300 DPI ML Systems profiling & vLLM-HF numerical parity figure from W&B exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WANDB_DIR = Path("/root/c-asan-rlvr/docs/wandb_runs")
OUT_PATH = Path("/root/c-asan-rlvr/docs/figures/systems_profiling.png")


def rolling_mean(arr: list[float], window: int = 10) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    out = np.empty_like(a)
    for i in range(len(a)):
        lo = max(0, i - window + 1)
        out[i] = a[lo : i + 1].mean()
    return out


def main() -> None:
    smoke = json.loads((WANDB_DIR / "smoke_15_mp92m3mk_summary.json").read_text())
    full = json.loads((WANDB_DIR / "full_250_xc8wby35_summary.json").read_text())

    # Exact per-step time breakdown (account for calls per step)
    def breakdown(s: dict) -> dict[str, float]:
        p = s["profiling_stats_sec"]
        step = p["train/step_time"]["mean"]
        vllm_gen = p["profiling/Time taken: GRPOTrainer.vLLM.generate"]["mean"]
        sync_w = p["profiling/Time taken: GRPOTrainer.sync_weights"]["mean"]
        sandbox = p["profiling/Time taken: GRPOTrainer.asan_sandbox_reward"]["mean"]
        # Multiple micro-batch calls per optimizer step
        logps_total = p["profiling/Time taken: GRPOTrainer._get_per_token_logps_and_entropies"]["mean"] * 5.0
        loss_total = p["profiling/Time taken: GRPOTrainer.compute_loss"]["mean"] * 4.0
        other = max(0.0, step - (vllm_gen + sync_w + sandbox + logps_total + loss_total))
        return {
            "vLLM Rollout\n(G=8, colocate)": vllm_gen,
            "Ref/Old Log-Probs\n(5 calls/step)": logps_total,
            "Policy Loss + Bwd\n(4 μ-batches/step)": loss_total,
            "ASan/UBSan Sandbox\n(16× bwrap, 24c)": sandbox,
            "LoRA→vLLM Sync\n(in-proc)": sync_w,
            "Tokenization/Other": other,
        }

    b_smoke = breakdown(smoke)
    b_full = breakdown(full)

    # Read full 250-step numerical parity series from CSV
    logp_diffs, is_ratios, is_min, is_max, steps = [], [], [], [], []
    with (WANDB_DIR / "full_250_xc8wby35_history.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            d = row.get("train/sampling/sampling_logp_difference/mean", "")
            r = row.get("train/sampling/importance_sampling_ratio/mean", "")
            if d and r:
                steps.append(len(steps) + 1)
                logp_diffs.append(float(d))
                is_ratios.append(float(r))
                is_min.append(float(row["train/sampling/importance_sampling_ratio/min"]))
                is_max.append(float(row["train/sampling/importance_sampling_ratio/max"]))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: Horizontal stacked/grouped bar of mean per-step timing (full-250)
    cats = list(b_full.keys())
    vals_full = [b_full[c] for c in cats]
    vals_smoke = [b_smoke[c] for c in cats]
    colors = ["#2563eb", "#7c3aed", "#0d9488", "#f59e0b", "#16a34a", "#94a3b8"]

    y = np.arange(len(cats))[::-1]
    ax1.barh(y + 0.18, vals_full, height=0.34, color=colors, edgecolor="white", label="Full 250 steps (xc8wby35)")
    ax1.barh(y - 0.18, vals_smoke, height=0.34, color=colors, alpha=0.45, edgecolor="#374151", linewidth=0.5, hatch="//", label="Smoke 15 steps (mp92m3mk)")
    for yi, vf, vs in zip(y, vals_full, vals_smoke):
        pct = 100.0 * vf / full["profiling_stats_sec"]["train/step_time"]["mean"]
        ax1.text(vf + 0.3, yi + 0.18, f"{vf:.2f}s ({pct:.1f}%)", va="center", fontsize=8.3, fontweight="bold", color="#111827")
        ax1.text(vs + 0.3, yi - 0.18, f"{vs:.2f}s", va="center", fontsize=7.6, color="#4b5563")
    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=9.2)
    ax1.set_xlabel("Mean Time per GRPO Step (seconds)")
    ax1.set_title("A. Per-Step Time Breakdown (1× H100 + 24 EPYC Cores)")
    ax1.set_xlim(0, max(vals_full) * 1.33)
    ax1.grid(axis="x", alpha=0.25, linestyle="--")
    ax1.grid(axis="y", visible=False)
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#e5e7eb", fontsize=8.8)

    # Panel B: vLLM <-> HF Mistral3 numerical parity across 250 steps
    ax2.fill_between(steps, is_min, is_max, color="#93c5fd", alpha=0.28, label="IS ratio [min, max] per step")
    l1 = ax2.plot(steps, is_ratios, color="#2563eb", alpha=0.35, linewidth=1.0)
    l2 = ax2.plot(steps, rolling_mean(is_ratios, 10), color="#1d4ed8", linewidth=2.2, label="IS ratio mean (MA-10)")
    ax2.axhline(1.0, color="#374151", linestyle=":", linewidth=1.2)
    ax2.set_xlabel("GRPO Step")
    ax2.set_ylabel("Importance Sampling Ratio (π_θ / π_vllm)", color="#1e3a8a")
    ax2.tick_params(axis="y", labelcolor="#1e3a8a")
    ax2.set_ylim(0.0, 2.2)
    ax2.set_xlim(1, 250)

    ax2b = ax2.twinx()
    ax2b.spines["top"].set_visible(False)
    ax2b.grid(False)
    l3 = ax2b.plot(steps, logp_diffs, color="#dc2626", alpha=0.35, linewidth=1.0)
    l4 = ax2b.plot(steps, rolling_mean(logp_diffs, 10), color="#b91c1c", linewidth=2.0, linestyle="--", label="|Δ log p| mean (MA-10)")
    ax2b.set_ylabel("Mean |log p_vllm − log p_HF|", color="#991b1b")
    ax2b.tick_params(axis="y", labelcolor="#991b1b")
    ax2b.set_ylim(0.0, 0.025)

    handles1, labels1 = ax2.get_legend_handles_labels()
    handles2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(handles1 + handles2, labels1 + labels2, loc="upper right", frameon=True, facecolor="white", edgecolor="#e5e7eb", fontsize=8.4)
    ax2.set_title("B. Colocated vLLM ↔ HF Mistral3 Numerical Parity")

    fig.suptitle(
        "ML Systems Profiling: Rollout-Bound GRPO, Sub-Second ASan Sandbox & Tight vLLM/HF Parity",
        fontsize=13.5, fontweight="bold", y=0.98,
    )
    fig.text(
        0.5, 0.01,
        "Source: non-downsampled W&B exports (mp92m3mk, xc8wby35) · Mean step time = 28.47s (250 steps, 8.85M total tokens, ~63 GB peak VRAM on 80 GB H100 PCIe).",
        ha="center", fontsize=8.2, color="#4b5563", style="italic",
    )
    plt.tight_layout(rect=(0, 0.04, 1, 0.94))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {OUT_PATH} (parity_points={len(steps)})")


if __name__ == "__main__":
    main()
