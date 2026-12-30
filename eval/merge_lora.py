#!/usr/bin/env python3
"""Merge a language_model-only PEFT LoRA adapter into Mistral3ForConditionalGeneration.

Verifies bit-for-bit preservation of vision_tower and multi_modal_projector weights,
merges LoRA deltas in torch.bfloat16, and saves safe_serialization=True weights plus
all tokenizer/processor/tekken files required by both transformers and vLLM.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dotenv import load_dotenv

ENV_PATH = REPO_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)
os.environ.setdefault("HF_HOME", "/scratch/hf_cache")

DEFAULT_BASE_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
DEFAULT_OUTPUT_DIR = "/scratch/c-asan-rlvr/merged_model"
EXTRA_TOKENIZER_FILES = (
    "tekken.json",
    "params.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "processor_config.json",
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Merge PEFT LoRA adapter into Mistral3ForConditionalGeneration for vLLM / HF inference."
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=DEFAULT_BASE_MODEL,
        help=f"Base HF model ID or local directory (default: {DEFAULT_BASE_MODEL}).",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        required=True,
        help="Path to saved PEFT LoRA adapter directory (e.g. best_adapter or final_adapter).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory for merged BF16 model (default: {DEFAULT_OUTPUT_DIR}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Device map for loading and merging weights (default: 'cpu').",
    )
    return parser


def _copy_missing_aux_files(base_model: str, output_dir: Path) -> list[str]:
    """Ensure tekken.json, params.json, and related Mistral vLLM files exist in output_dir."""
    from huggingface_hub import hf_hub_download

    copied: list[str] = []
    base_path = Path(base_model)

    for fname in EXTRA_TOKENIZER_FILES:
        dst = output_dir / fname
        if dst.exists():
            continue
        if base_path.is_dir() and (base_path / fname).exists():
            shutil.copy2(base_path / fname, dst)
            copied.append(fname)
            continue
        try:
            cached = hf_hub_download(repo_id=base_model, filename=fname, local_files_only=True)
            shutil.copy2(cached, dst)
            copied.append(fname)
        except Exception:
            try:
                downloaded = hf_hub_download(repo_id=base_model, filename=fname)
                shutil.copy2(downloaded, dst)
                copied.append(fname)
            except Exception:
                pass
    return copied


def merge_lora_adapter(
    base_model_id: str,
    adapter_dir: str | Path,
    output_dir: str | Path,
    device: str = "cpu",
) -> dict[str, Any]:
    import torch
    from peft import PeftModel
    from transformers import AutoProcessor, AutoTokenizer, Mistral3ForConditionalGeneration

    t0 = time.perf_counter()
    adapter_path = Path(adapter_dir)
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter directory does not exist: {adapter_path}")
    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(f"Missing adapter_config.json in {adapter_path}")

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(
        f"[merge_lora] Loading base model '{base_model_id}' in torch.bfloat16 on device='{device}'...",
        flush=True,
    )
    base_model = Mistral3ForConditionalGeneration.from_pretrained(
        base_model_id,
        dtype=torch.bfloat16,
        device_map=device,
    )

    # Snapshot exact vision_tower and multi_modal_projector tensors before applying LoRA.
    mm_snapshots: dict[str, torch.Tensor] = {}
    for prefix, submod in (
        ("vision_tower", base_model.model.vision_tower),
        ("multi_modal_projector", base_model.model.multi_modal_projector),
    ):
        for name, param in submod.named_parameters():
            mm_snapshots[f"{prefix}.{name}"] = param.detach().cpu().clone()

    # Snapshot first language_model target projection to confirm merge delta statistics.
    lm_probe_snapshots: dict[str, torch.Tensor] = {}
    for name, param in base_model.model.language_model.named_parameters():
        if any(t in name for t in ("q_proj.weight", "v_proj.weight", "down_proj.weight")):
            lm_probe_snapshots[name] = param.detach().cpu().clone()
            if len(lm_probe_snapshots) >= 6:
                break

    print(f"[merge_lora] Applying PEFT adapter from {adapter_path}...", flush=True)
    peft_model = PeftModel.from_pretrained(base_model, str(adapter_path))

    leaked_lora = [
        name
        for name, _ in peft_model.named_parameters()
        if "lora_" in name and ("vision_tower" in name or "multi_modal_projector" in name)
    ]
    if leaked_lora:
        raise AssertionError(
            f"Adapter contains unexpected LoRA tensors in vision_tower/multi_modal_projector: {leaked_lora[:5]}"
        )

    print("[merge_lora] Running merge_and_unload()...", flush=True)
    merged_model = peft_model.merge_and_unload()

    # Bit-for-bit verification of multimodal towers post-merge.
    changed_mm: list[str] = []
    for prefix, submod in (
        ("vision_tower", merged_model.model.vision_tower),
        ("multi_modal_projector", merged_model.model.multi_modal_projector),
    ):
        for name, param in submod.named_parameters():
            key = f"{prefix}.{name}"
            if not torch.equal(param.detach().cpu(), mm_snapshots[key]):
                changed_mm.append(key)

    if changed_mm:
        raise AssertionError(
            f"vision_tower or multi_modal_projector weights were altered during merge: {changed_mm[:5]}"
        )

    max_lm_abs_diff = 0.0
    for name, param in merged_model.model.language_model.named_parameters():
        if name in lm_probe_snapshots:
            diff = (param.detach().cpu().float() - lm_probe_snapshots[name].float()).abs().max().item()
            max_lm_abs_diff = max(max_lm_abs_diff, diff)

    del mm_snapshots, lm_probe_snapshots

    print(
        f"[merge_lora] Verified {len( list(merged_model.model.vision_tower.parameters()) ) + len( list(merged_model.model.multi_modal_projector.parameters()) )} "
        f"vision/projector tensors bit-for-bit unchanged (sampled LM max |delta|={max_lm_abs_diff:.6e}).",
        flush=True,
    )

    print(f"[merge_lora] Saving merged model (safe_serialization=True) to {out_path}...", flush=True)
    merged_model.save_pretrained(str(out_path), safe_serialization=True)

    print("[merge_lora] Saving tokenizer and processor files...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, mode="agnostic")
    tokenizer.save_pretrained(str(out_path))

    try:
        processor = AutoProcessor.from_pretrained(base_model_id)
        processor.save_pretrained(str(out_path))
    except Exception as exc:
        print(f"[merge_lora] Note: AutoProcessor.save_pretrained skipped ({exc})", flush=True)

    copied_aux = _copy_missing_aux_files(base_model_id, out_path)

    elapsed = time.perf_counter() - t0
    meta = {
        "base_model": base_model_id,
        "adapter_dir": str(adapter_path),
        "output_dir": str(out_path),
        "dtype": "bfloat16",
        "vision_projector_unchanged": True,
        "sampled_lm_max_abs_delta": max_lm_abs_diff,
        "copied_aux_files": copied_aux,
        "elapsed_sec": round(elapsed, 2),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    (out_path / "merge_metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(
        f"[merge_lora] Merge complete in {elapsed:.2f}s -> {out_path} "
        f"(files: {sorted(p.name for p in out_path.iterdir())})",
        flush=True,
    )
    return meta


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    merge_lora_adapter(
        base_model_id=args.base_model,
        adapter_dir=args.adapter_dir,
        output_dir=args.output_dir,
        device=args.device,
    )


if __name__ == "__main__":
    main()
