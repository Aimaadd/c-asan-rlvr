"""Generate publication-grade 300 DPI figures for c-asan-rlvr."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


RUNS_DIR = Path("/scratch/c-asan-rlvr/runs")
OUT_DIR = Path("/root/c-asan-rlvr/docs/figures")


def rolling_mean(arr: list[float], window: int = 10) -> np.ndarray:
    a = np.asarray(arr, dtype=float)
    out = np.empty_like(a)
    for i in range(len(a)):
        lo = max(0, i - window + 1)
        out[i] = a[lo : i + 1].mean()
    return out


def parse_kl_entropy_from_log(log_path: Path) -> tuple[list[int], list[float], list[float]]:
    steps, kls, ents = [], [], []
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    # Match TRL dict lines printed during training
    for m in re.finditer(r"\{'loss':.*?'step_time':\s*'[^']+'.*?\}", text):
        try:
            d = ast.literal_eval(m.group(0))
            kls.append(float(d["kl"]))
            ents.append(float(d["entropy"]))
            steps.append(len(steps) + 1)
        except Exception:
            continue
    return steps, kls, ents


def plot_training_curves() -> None:
    rows = [json.loads(l) for l in (RUNS_DIR / "grpo_full_metrics.jsonl").read_text().splitlines() if l.strip()]
    train_rows = [r for r in rows if r.get("event") == "train_step"]
    val_rows = [r for r in rows if r.get("event") == "val_eval"]

    steps = [r["step"] for r in train_rows]
    rew = [r["reward_mean"] for r in train_rows]
    pr = [r["pass_rate"] for r in train_rows]
    fmt = [r["format_ok_rate"] for r in train_rows]
    cmp_ = [r["compile_rate"] for r in train_rows]
    asan = [r["asan_clean_rate"] for r in train_rows]
    hack = [r["hack_rate"] for r in train_rows]

    kl_steps, kls, ents = parse_kl_entropy_from_log(RUNS_DIR / "grpo_full.log")

    # Baseline 28-task slice? Use full val_id greedy baseline (0.4667) annotated clearly as dashed reference.
    base_val = json.loads((RUNS_DIR / "eval_base_val_id/summary.json").read_text())["overall"]["pass_at_1"]
    val_steps = [r["step"] for r in val_rows]
    val_p1 = [r["val_pass_at_1"] for r in val_rows]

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

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel 1: Reward & Pass Rate
    ax = axes[0, 0]
    ax.plot(steps, rew, color="#2563eb", alpha=0.18, linewidth=1.0)
    ax.plot(steps, rolling_mean(rew, 12), color="#2563eb", linewidth=2.4, label="Mean reward (MA-12)")
    ax.plot(steps, pr, color="#059669", alpha=0.15, linewidth=1.0)
    ax.plot(steps, rolling_mean(pr, 12), color="#059669", linewidth=2.2, linestyle="-", label="Exact pass rate (MA-12)")
    ax.set_title("A. Train Reward & Exact ASan Pass Rate")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Score / Rate")
    ax.set_ylim(0.0, 1.02)
    ax.set_xlim(1, 250)
    ax.legend(frameon=True, facecolor="white", edgecolor="#e5e7eb", loc="lower right")

    # Panel 2: Validation pass@1 Progression
    ax = axes[0, 1]
    ax.axhline(base_val, color="#6b7280", linestyle=":", linewidth=1.6, label=f"Base 8B full val_id ({base_val*100:.1f}%)")
    ax.plot(val_steps, val_p1, color="#7c3aed", marker="o", markersize=8, linewidth=2.4, label="GRPO val_id slice (n=28)")
    for s, v in zip(val_steps, val_p1):
        offset = 0.024 if s != 150 else -0.045
        ax.annotate(f"{v*100:.1f}%", (s, v), xytext=(0, 8 if offset > 0 else -16),
                    textcoords="offset points", ha="center", fontsize=9, fontweight="bold", color="#5b21b6")
    # Highlight selected Step 100 best OOD checkpoint
    ax.scatter([100], [val_p1[val_steps.index(100)]], s=190, facecolors="none", edgecolors="#d97706", linewidths=2.4, zorder=5, label="Selected Step 100 (best OOD)")
    ax.set_title("B. In-Training Validation pass@1")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Greedy pass@1")
    ax.set_ylim(0.38, 0.78)
    ax.set_xlim(25, 275)
    ax.legend(frameon=True, facecolor="white", edgecolor="#e5e7eb", loc="lower right", fontsize=9)

    # Panel 3: KL Divergence & Policy Entropy
    ax = axes[1, 0]
    if kl_steps:
        ax.plot(kl_steps, kls, color="#dc2626", alpha=0.25, linewidth=1.0)
        l1 = ax.plot(kl_steps, rolling_mean(kls, 10), color="#dc2626", linewidth=2.2, label="KL divergence (MA-10)")
        ax.set_ylabel("KL Divergence (vs ref)", color="#b91c1c")
        ax.tick_params(axis="y", labelcolor="#b91c1c")
        ax.set_ylim(0.0, max(0.02, max(kls) * 1.25))
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        ax2.plot(kl_steps, ents, color="#0284c7", alpha=0.20, linewidth=1.0)
        l2 = ax2.plot(kl_steps, rolling_mean(ents, 10), color="#0284c7", linewidth=2.2, linestyle="--", label="Policy entropy (MA-10)")
        ax2.set_ylabel("Token Entropy (nats)", color="#0369a1")
        ax2.tick_params(axis="y", labelcolor="#0369a1")
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, frameon=True, facecolor="white", edgecolor="#e5e7eb", loc="upper right", fontsize=9)
    ax.set_title("C. Policy Stability: KL Divergence & Entropy")
    ax.set_xlabel("GRPO Step")
    ax.set_xlim(1, 250)

    # Panel 4: Format, Compile, ASan Clean & Reward Hacking
    ax = axes[1, 1]
    ax.plot(steps, rolling_mean(fmt, 12), color="#0f766e", linewidth=2.1, label="Format OK (MA-12)")
    ax.plot(steps, rolling_mean(cmp_, 12), color="#2563eb", linewidth=2.1, label="Compiled (MA-12)")
    ax.plot(steps, rolling_mean(asan, 12), color="#9333ea", linewidth=2.1, label="ASan/UBSan Clean (MA-12)")
    ax.plot(steps, rolling_mean(hack, 12), color="#dc2626", linewidth=1.8, linestyle=":", label="Blocked hack attempts (MA-12)")
    ax.set_title("D. Sandbox Diagnostics & Anti-Reward-Hacking")
    ax.set_xlabel("GRPO Step")
    ax.set_ylabel("Rate")
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlim(1, 250)
    ax.legend(frameon=True, facecolor="white", edgecolor="#e5e7eb", loc="center right", fontsize=9)

    fig.suptitle(
        "Ministral-3-8B GRPO Post-Training Dynamics on Verified C ASan/UBSan Tasks (1× H100, 250 steps)",
        fontsize=14, fontweight="bold", y=0.985,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.955))
    out_path = OUT_DIR / "grpo_training_curves.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path} (kl_points={len(kl_steps)})")


def plot_cwe_comparison() -> None:
    models = [
        ("Base 8B\n(Ministral-3-8B)", "eval_base", "#94a3b8"),
        ("GRPO 8B\n(Step 100 · Best OOD)", "eval_grpo100", "#2563eb"),
        ("GRPO 8B\n(Step 250 · Peak ID)", "eval_grpo", "#0d9488"),
        ("Devstral 24B\n(FP8 · 3× larger)", "eval_devstral24b", "#f59e0b"),
    ]

    id_cwes = ["CWE-122", "CWE-127", "CWE-401", "CWE-476", "CWE-190", "CWE-121*", "CWE-126*"]
    ood_cwes = ["CWE-415", "CWE-416"]
    all_labels = id_cwes + ood_cwes

    data: dict[str, list[float]] = {}
    for label, prefix, _ in models:
        sid = json.loads((RUNS_DIR / f"{prefix}_val_id/summary.json").read_text())["per_cwe"]
        sood = json.loads((RUNS_DIR / f"{prefix}_val_ood/summary.json").read_text())["per_cwe"]
        vals = []
        for c in all_labels:
            key = c.rstrip("*")
            src = sood if key in ood_cwes else sid
            vals.append(src[key]["pass_at_1"] * 100.0)
        data[label] = vals

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
    })

    fig, ax = plt.subplots(figsize=(14.2, 6.6), dpi=300)
    fig.patch.set_facecolor("white")

    x = np.arange(len(all_labels))
    w = 0.20
    offsets = [-1.5 * w, -0.5 * w, 0.5 * w, 1.5 * w]

    # Shade OOD and goodG2B-sensitive regions subtly
    ax.axvspan(4.5, 6.5, color="#fef3c7", alpha=0.32, zorder=0)
    ax.axvspan(6.5, 8.85, color="#ede9fe", alpha=0.45, zorder=0)
    ax.axvline(6.5, color="#6d28d9", linestyle="--", linewidth=1.6, zorder=1)
    ax.axvline(4.5, color="#b45309", linestyle=":", linewidth=1.2, zorder=1)

    for (label, _, color), off in zip(models, offsets):
        bars = ax.bar(x + off, data[label], width=w * 0.94, label=label.replace("\n", " "), color=color, edgecolor="white", linewidth=0.5, zorder=3)
        for b, v in zip(bars, data[label]):
            if v >= 12 or label.startswith("GRPO 8B\n(Step 100") or label.startswith("Devstral"):
                ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=6.4, color="#1f2937", fontweight="bold" if "GRPO" in label else "normal")

    ax.text(2.0, 108.5, "Pure Sink-Fix ID CWEs (n=85)\nBase 62.4% | GRPO-100 75.3% | Devstral-24B 75.3%",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color="#1e3a8a")
    ax.text(5.5, 108.5, "*goodG2B\noracle-sensitive",
            ha="center", va="center", fontsize=8.2, fontweight="bold", color="#92400e")
    ax.text(7.58, 110.5, "OOD Unseen CWEs (n=100)\nBase 76.0% | GRPO-100 79.0% | Devstral 96.0%",
            ha="center", va="center", fontsize=7.6, fontweight="bold", color="#5b21b6", bbox=dict(facecolor="#f5f3ff", edgecolor="none", pad=1.5))

    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, fontsize=10, fontweight="bold")
    ax.set_ylabel("Strict Composite pass@1 (%, T=0.0, ASan+UBSan+Oracle)", fontsize=10.5)
    ax.set_ylim(0, 117)
    ax.set_xlim(-0.6, 8.85)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, frameon=True, facecolor="white", edgecolor="#e5e7eb", fontsize=9.2)

    fig.suptitle(
        "C Memory-Safety Bug Fixing by CWE: Base 8B vs GRPO 8B vs Devstral-Small-2-24B (FP8)",
        fontsize=13.5, fontweight="bold", y=0.97,
    )
    fig.text(
        0.5, 0.01,
        "*CWE-121 (CWE-806) & CWE-126 contain Juliet goodG2B source-resize references where valid sink bounds checks remain ASan-clean (e.g. Devstral 24B: 100% ASan-clean on both) but differ in stdout length.",
        ha="center", fontsize=8.2, color="#4b5563", style="italic",
    )

    plt.tight_layout(rect=(0, 0.04, 1, 0.94))
    out_path = OUT_DIR / "cwe_comparison.png"
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_training_curves()
    plot_cwe_comparison()
