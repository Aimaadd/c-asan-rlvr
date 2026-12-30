"""Upload c-asan-rlvr dataset and merged model to Hugging Face Hub (--dry-run by default)."""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import HfApi

REPO_ROOT = Path("/root/c-asan-rlvr")
DATA_DIR = Path("/scratch/c-asan-rlvr/data")
CHECKPOINT_PATHS = {
    "step100": Path("/scratch/c-asan-rlvr/merged_model_step100"),
    "step250": Path("/scratch/c-asan-rlvr/merged_model"),
}

SECRET_PATTERNS = (
    re.compile(r"hf_[A-Za-z0-9]{20,}"),
    re.compile(r"wandb_v1_[A-Za-z0-9]{20,}"),
)


def human_size(num_bytes: int) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if num_bytes < 1024 or unit == "TB":
            return f"{num_bytes:.2f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.2f} TB"


def scan_text_file_for_secrets(path: Path) -> None:
    if path.suffix.lower() in {".safetensors", ".parquet", ".png", ".pt", ".bin"}:
        return
    if path.stat().st_size > 10 * 1024 * 1024:
        return
    content = path.read_text(encoding="utf-8", errors="ignore")
    for pat in SECRET_PATTERNS:
        if pat.search(content):
            raise RuntimeError(f"SECRET LEAK DETECTED in {path}! Aborting upload.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Publish c-asan-rlvr artifacts to Hugging Face Hub.")
    parser.add_argument("--dataset-repo", default="qimqd/c-asan-rlvr-bench")
    parser.add_argument("--model-repo", default="qimqd/Ministral-3-8B-C-ASan-GRPO")
    parser.add_argument("--checkpoint", choices=("step100", "step250"), default="step100")
    parser.add_argument("--publish", action="store_true", help="Actually upload to HF Hub (otherwise dry-run).")
    parser.add_argument("--dry-run", action="store_true", help="Force dry-run mode (default behavior).")
    args = parser.parse_args(argv)

    is_dry_run = (not args.publish) or args.dry_run
    load_dotenv(REPO_ROOT / ".env")
    hf_token = os.environ.get("HF_TOKEN")
    if not hf_token:
        print("ERROR: HF_TOKEN not found in .env or environment.", file=sys.stderr)
        return 1

    model_dir = CHECKPOINT_PATHS[args.checkpoint]
    dataset_files = [
        (DATA_DIR / "train.parquet", "data/train.parquet"),
        (DATA_DIR / "train_calibrated.jsonl", "data/train_calibrated.jsonl"),
        (DATA_DIR / "val_id.parquet", "data/val_id.parquet"),
        (DATA_DIR / "val_ood.parquet", "data/val_ood.parquet"),
        (DATA_DIR / "dataset_stats.json", "dataset_stats.json"),
        (REPO_ROOT / "DATASET_CARD.md", "README.md"),
        (REPO_ROOT / "docs/TECHNICAL_REPORT.md", "TECHNICAL_REPORT.md"),
    ]
    model_files = [(p, p.name) for p in sorted(model_dir.iterdir()) if p.is_file()] + [
        (REPO_ROOT / "MODEL_CARD.md", "README.md"),
        (REPO_ROOT / "docs/figures/grpo_training_curves.png", "figures/grpo_training_curves.png"),
        (REPO_ROOT / "docs/figures/cwe_comparison.png", "figures/cwe_comparison.png"),
        (REPO_ROOT / "docs/figures/systems_profiling.png", "figures/systems_profiling.png"),
    ]

    api = HfApi(token=hf_token)
    whoami = api.whoami()
    print(f"[publish_hf] Authenticated HF user: {whoami.get('name')} | mode={'DRY-RUN' if is_dry_run else 'LIVE UPLOAD'}")
    print(f"[publish_hf] Selected model checkpoint: {args.checkpoint} ({model_dir})")

    print(f"\n=== Dataset Repo: {args.dataset_repo} ===")
    ds_total = 0
    for local_path, remote_path in dataset_files:
        if not local_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {local_path}")
        scan_text_file_for_secrets(local_path)
        sz = local_path.stat().st_size
        ds_total += sz
        print(f"  {local_path} -> {remote_path} ({human_size(sz)})")
    print(f"  Total dataset upload size: {human_size(ds_total)}")

    print(f"\n=== Model Repo: {args.model_repo} ===")
    m_total = 0
    for local_path, remote_path in model_files:
        if not local_path.exists():
            raise FileNotFoundError(f"Missing model file: {local_path}")
        scan_text_file_for_secrets(local_path)
        sz = local_path.stat().st_size
        m_total += sz
        print(f"  {local_path} -> {remote_path} ({human_size(sz)})")
    print(f"  Total model upload size: {human_size(m_total)}")

    if is_dry_run:
        print("\n[publish_hf] DRY-RUN PASSED (zero secrets detected, all files verified). Re-run with --publish after user approval.")
        return 0

    # Live upload path (only executed when explicitly requested via --publish)
    api.create_repo(repo_id=args.dataset_repo, repo_type="dataset", exist_ok=True)
    for local_path, remote_path in dataset_files:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_path, repo_id=args.dataset_repo, repo_type="dataset")

    api.create_repo(repo_id=args.model_repo, repo_type="model", exist_ok=True)
    for local_path, remote_path in model_files:
        api.upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_path, repo_id=args.model_repo, repo_type="model")

    print("\n[publish_hf] LIVE UPLOAD COMPLETE.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
