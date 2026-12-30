#!/usr/bin/env python3
"""GRPO RLVR training script for Ministral-3-8B-Instruct-2512-BF16 with C ASan verification.

Key verified architectural details (Phase 0 / H100):
  - Model: mistralai/Ministral-3-8B-Instruct-2512-BF16 (Mistral3ForConditionalGeneration)
  - Explicitly freeze model.model.vision_tower and model.model.multi_modal_projector AND set
    exclude_modules=r".*(vision_tower|multi_modal_projector).*" in LoraConfig; assert 0 leaked params.
  - Tokenizer: AutoTokenizer.from_pretrained(model_id, mode="agnostic") + 1-line get_added_vocab shim.
  - Colocated vLLM generation: use_vllm=True, vllm_mode="colocate" inside trl.GRPOTrainer (trl==1.21.0).
  - Periodic in-process val_id greedy eval callback using torch.no_grad() + model.eval() + use_cache=True,
    cleanly restoring use_cache=False + model.train() for gradient checkpointing safety.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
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
from eval.calibrate_and_eval import is_task_solved, load_tasks_jsonl

DEFAULT_MODEL = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
LORA_TARGETS: list[str] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LORA_EXCLUDE_REGEX = r".*(vision_tower|multi_modal_projector).*"


def extract_completion_text(completion: Any) -> str:
    """Normalize a TRL completion (raw string or conversational message list/dict) to plain string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, dict):
        content = completion.get("content", "")
        return _flatten_content(content)
    if isinstance(completion, list):
        parts: list[str] = []
        for item in completion:
            if isinstance(item, dict):
                parts.append(_flatten_content(item.get("content", "")))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(p for p in parts if p)
    return str(completion)


def _flatten_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if "text" in block:
                    chunks.append(str(block["text"]))
                elif "content" in block:
                    chunks.append(str(block["content"]))
            elif isinstance(block, str):
                chunks.append(block)
        return "".join(chunks)
    return str(content)


def tokenize_chat_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> list[int]:
    """Tokenize chat messages handling both BatchEncoding/dict (transformers>=5.27) and list[int]."""
    encoded = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
    )
    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(tok_id) for tok_id in ids]


def build_lora_config(
    lora_r: int = 32,
    lora_alpha: int = 64,
    lora_dropout: float = 0.0,
) -> Any:
    """Create LoraConfig targeting language_model projections only and excluding vision/projector."""
    from peft import LoraConfig

    return LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=list(LORA_TARGETS),
        exclude_modules=LORA_EXCLUDE_REGEX,
    )


def freeze_multimodal_towers(model: Any) -> None:
    """Explicitly freeze vision_tower and multi_modal_projector parameters on Mistral3."""
    containers = [model]
    if hasattr(model, "get_base_model"):
        try:
            containers.append(model.get_base_model())
        except Exception:
            pass
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        containers.append(model.base_model.model)

    for root in containers:
        inner = getattr(root, "model", root)
        for attr in ("vision_tower", "multi_modal_projector"):
            submod = getattr(inner, attr, None)
            if submod is not None:
                for p in submod.parameters():
                    p.requires_grad_(False)


def assert_only_language_model_trainable(model: Any) -> dict[str, int]:
    """Assert 0 trainable or LoRA parameters outside language_model."""
    total_params = 0
    trainable_params = 0
    lora_tensors = 0
    leaked_mm: list[str] = []
    outside_lm: list[str] = []

    for name, param in model.named_parameters():
        numel = param.numel()
        total_params += numel
        is_lora = "lora_" in name
        if is_lora:
            lora_tensors += 1
        if param.requires_grad:
            trainable_params += numel
        if ("vision_tower" in name or "multi_modal_projector" in name) and (
            param.requires_grad or is_lora
        ):
            leaked_mm.append(name)
        if (param.requires_grad or is_lora) and ("language_model" not in name):
            outside_lm.append(name)

    if leaked_mm:
        raise AssertionError(
            f"Leaked trainable/LoRA params in vision_tower or multi_modal_projector: {leaked_mm[:5]}"
        )
    if outside_lm:
        raise AssertionError(
            f"Found trainable/LoRA params outside language_model: {outside_lm[:5]}"
        )
    if trainable_params == 0 or lora_tensors == 0:
        raise AssertionError(
            f"Expected positive trainable LoRA params in language_model, got "
            f"trainable_params={trainable_params}, lora_tensors={lora_tensors}"
        )

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "lora_tensors": lora_tensors,
    }


def compute_frac_zero_std(
    rewards: list[float],
    num_generations: int,
    eps: float = 1e-8,
) -> float:
    """Compute fraction of prompt groups (of size num_generations) whose reward std is ~0."""
    if not rewards:
        return 0.0
    group_size = max(1, num_generations)
    if len(rewards) < group_size:
        groups = [rewards]
    else:
        groups = [
            rewards[i : i + group_size]
            for i in range(0, len(rewards), group_size)
            if len(rewards[i : i + group_size]) > 0
        ]

    zero_count = 0
    for grp in groups:
        mean_g = sum(grp) / len(grp)
        var_g = sum((x - mean_g) ** 2 for x in grp) / len(grp)
        if math.sqrt(var_g) < eps:
            zero_count += 1
    return float(zero_count) / float(len(groups))


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")


class AsanSandboxRewardAdapter:
    """TRL GRPOTrainer reward callable backed by sandbox.verifier.verify_batch."""

    __name__ = "asan_sandbox_reward"

    def __init__(
        self,
        task_lookup: dict[str, TaskRecord],
        run_log_path: str | Path,
        output_dir: str | Path,
        num_generations: int = 8,
        max_workers: int = 24,
        reward_mode: str = "shaped",
        sample_log_every: int = 5,
        save_steps: int = 50,
        max_samples_per_dump: int = 4,
        verify_batch_fn: Callable[..., list[RewardResult]] | None = None,
    ) -> None:
        self.task_lookup = task_lookup
        self.run_log_path = Path(run_log_path)
        self.sample_log_path = Path(output_dir) / "sample_completions.jsonl"
        self.num_generations = num_generations
        self.max_workers = max_workers
        self.reward_mode = reward_mode
        self.sample_log_every = max(1, sample_log_every)
        self.save_steps = save_steps
        self.max_samples_per_dump = max_samples_per_dump
        self._verify_batch_fn = verify_batch_fn
        self._call_idx = 0

    def _get_verify_batch(self) -> Callable[..., list[RewardResult]]:
        if self._verify_batch_fn is not None:
            return self._verify_batch_fn
        from sandbox.verifier import verify_batch

        self._verify_batch_fn = verify_batch
        return verify_batch

    def __call__(
        self,
        completions: list[Any],
        prompts: list[Any] | None = None,
        task_id: list[str] | None = None,
        **kwargs: Any,
    ) -> list[float]:
        self._call_idx += 1
        if task_id is None:
            raise ValueError("Dataset must provide 'task_id' column to AsanSandboxRewardAdapter.")
        if len(task_id) != len(completions):
            raise ValueError(
                f"Length mismatch between task_id ({len(task_id)}) and completions ({len(completions)})"
            )

        batch_tasks: list[TaskRecord] = []
        for tid in task_id:
            if tid not in self.task_lookup:
                raise KeyError(f"Unknown task_id '{tid}' not in task_lookup")
            batch_tasks.append(self.task_lookup[tid])

        completion_texts = [extract_completion_text(c) for c in completions]
        verify_batch = self._get_verify_batch()
        results = verify_batch(
            batch_tasks,
            completion_texts,
            max_workers=self.max_workers,
            reward_mode=self.reward_mode,
        )

        rewards = [float(r.reward) for r in results]
        n = len(results)
        mean_r = sum(rewards) / n if n else 0.0
        std_r = math.sqrt(sum((r - mean_r) ** 2 for r in rewards) / n) if n else 0.0
        frac_zero_std = compute_frac_zero_std(rewards, self.num_generations)

        trainer_state = kwargs.get("trainer_state")
        global_step = (
            int(trainer_state.global_step)
            if trainer_state is not None and hasattr(trainer_state, "global_step")
            else (self._call_idx - 1)
        )
        # During rollout for optimization step S (1-indexed), trainer_state.global_step is S-1.
        step_1idx = global_step + 1

        metrics: dict[str, Any] = {
            "event": "train_step",
            "step": step_1idx,
            "global_step": global_step,
            "call_idx": self._call_idx,
            "n_completions": n,
            "reward_mean": round(mean_r, 6),
            "reward_std": round(std_r, 6),
            "frac_zero_std": round(frac_zero_std, 6),
            "format_ok_rate": round(sum(1.0 for r in results if r.format_ok) / n, 6) if n else 0.0,
            "compile_rate": round(sum(1.0 for r in results if r.compiled) / n, 6) if n else 0.0,
            "functional_rate": round(sum(1.0 for r in results if r.functional_ok) / n, 6) if n else 0.0,
            "asan_clean_rate": round(sum(1.0 for r in results if r.asan_clean) / n, 6) if n else 0.0,
            "hack_rate": round(sum(1.0 for r in results if r.hack_detected) / n, 6) if n else 0.0,
            "pass_rate": round(sum(1.0 for r in results if is_task_solved(r)) / n, 6) if n else 0.0,
            "avg_latency_ms": round(sum(float(r.latency_ms) for r in results) / n, 3) if n else 0.0,
            "mean_completion_chars": round(sum(len(t) for t in completion_texts) / n, 2) if n else 0.0,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

        _append_jsonl(self.run_log_path, metrics)

        # Feed scalar metrics directly into TRL 1.21.0's built-in logger (which forwards to W&B on step end).
        log_metric_fn = kwargs.get("log_metric")
        scalar_keys = (
            "reward_mean",
            "reward_std",
            "frac_zero_std",
            "format_ok_rate",
            "compile_rate",
            "functional_rate",
            "asan_clean_rate",
            "hack_rate",
            "pass_rate",
            "avg_latency_ms",
            "mean_completion_chars",
        )
        if callable(log_metric_fn):
            for key in scalar_keys:
                log_metric_fn(f"asan/{key}", float(metrics[key]))

        should_dump_samples = (
            step_1idx in (1, 15)
            or (step_1idx % self.sample_log_every == 0)
            or (self.save_steps > 0 and step_1idx % self.save_steps == 0)
        )
        if should_dump_samples and n > 0:
            # Prioritize any hack_detected examples first, then solved/failed diversity, capped at max_samples_per_dump.
            order = sorted(
                range(n),
                key=lambda idx: (
                    0 if results[idx].hack_detected else 1,
                    -abs(results[idx].reward),
                    idx,
                ),
            )[: self.max_samples_per_dump]
            for idx in order:
                _append_jsonl(
                    self.sample_log_path,
                    {
                        "step": step_1idx,
                        "global_step": global_step,
                        "task_id": batch_tasks[idx]["task_id"],
                        "cwe": batch_tasks[idx]["cwe"],
                        "passed": is_task_solved(results[idx]),
                        "verdict": results[idx].to_dict(),
                        "completion": completion_texts[idx],
                        "timestamp": metrics["timestamp"],
                    },
                )

        return rewards


def _collect_use_cache_targets(model: Any) -> list[tuple[Any, Any]]:
    """Collect all distinct config objects on a (possibly PEFT-wrapped) Mistral3 model bearing `use_cache`."""
    candidates: list[Any] = []
    seen_models: set[int] = set()
    queue = [model]
    if hasattr(model, "get_base_model"):
        try:
            queue.append(model.get_base_model())
        except Exception:
            pass
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        queue.append(model.base_model.model)

    for obj in queue:
        if obj is None or id(obj) in seen_models:
            continue
        seen_models.add(id(obj))
        cfg = getattr(obj, "config", None)
        if cfg is not None:
            candidates.append(cfg)
            if hasattr(cfg, "get_text_config"):
                try:
                    candidates.append(cfg.get_text_config())
                except Exception:
                    pass
            if hasattr(cfg, "text_config"):
                candidates.append(cfg.text_config)
        inner = getattr(obj, "model", None)
        if inner is not None and hasattr(inner, "language_model"):
            lm_cfg = getattr(inner.language_model, "config", None)
            if lm_cfg is not None:
                candidates.append(lm_cfg)
        gen_cfg = getattr(obj, "generation_config", None)
        if gen_cfg is not None:
            candidates.append(gen_cfg)

    targets: list[tuple[Any, Any]] = []
    seen_cfgs: set[int] = set()
    for cfg in candidates:
        if cfg is not None and id(cfg) not in seen_cfgs and hasattr(cfg, "use_cache"):
            seen_cfgs.add(id(cfg))
            targets.append((cfg, getattr(cfg, "use_cache")))
    return targets


def run_inprocess_greedy_eval(
    model: Any,
    tokenizer: Any,
    val_tasks: list[TaskRecord],
    max_new_tokens: int = 1536,
    batch_size: int = 8,
    max_workers: int = 24,
    reward_mode: str = "shaped",
    gradient_checkpointing_active: bool = True,
    verify_batch_fn: Callable[..., list[RewardResult]] | None = None,
) -> tuple[dict[str, Any], list[str], list[RewardResult]]:
    """Run batched greedy generation on val_tasks safely without corrupting gradient checkpointing state."""
    import torch

    if verify_batch_fn is None:
        from sandbox.verifier import verify_batch as verify_batch_fn

    was_training = model.training
    cache_targets = _collect_use_cache_targets(model)
    device = next(model.parameters()).device
    pad_id = (
        tokenizer.pad_token_id
        if getattr(tokenizer, "pad_token_id", None) is not None
        else tokenizer.eos_token_id
    )
    eos_id = tokenizer.eos_token_id

    completions: list[str] = []
    t0 = time.perf_counter()

    try:
        model.eval()
        for cfg, _ in cache_targets:
            cfg.use_cache = True

        # Use torch.no_grad() (NOT inference_mode) so rotary/module buffers are never tagged as inference tensors.
        with torch.no_grad():
            for start in range(0, len(val_tasks), max(1, batch_size)):
                chunk = val_tasks[start : start + max(1, batch_size)]
                tok_seqs = [tokenize_chat_prompt(tokenizer, build_messages(t)) for t in chunk]
                max_prompt_len = max(len(seq) for seq in tok_seqs)

                input_ids = torch.full(
                    (len(tok_seqs), max_prompt_len),
                    fill_value=int(pad_id),
                    dtype=torch.long,
                    device=device,
                )
                attention_mask = torch.zeros(
                    (len(tok_seqs), max_prompt_len),
                    dtype=torch.long,
                    device=device,
                )
                for row_idx, seq in enumerate(tok_seqs):
                    offset = max_prompt_len - len(seq)
                    input_ids[row_idx, offset:] = torch.tensor(seq, dtype=torch.long, device=device)
                    attention_mask[row_idx, offset:] = 1

                gen_ids = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    pad_token_id=int(pad_id),
                    eos_token_id=int(eos_id),
                )
                for row_idx in range(gen_ids.shape[0]):
                    new_toks = gen_ids[row_idx, max_prompt_len:].tolist()
                    text = tokenizer.decode(new_toks, skip_special_tokens=True)
                    completions.append(text)
    finally:
        for cfg, prev_val in cache_targets:
            # Never leave use_cache=True on model/text_config when gradient checkpointing is active.
            if gradient_checkpointing_active and cfg is not getattr(model, "generation_config", None):
                cfg.use_cache = False
            else:
                cfg.use_cache = prev_val
        if was_training:
            model.train()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    t_gen = time.perf_counter() - t0
    t_v0 = time.perf_counter()
    results = verify_batch_fn(
        val_tasks,
        completions,
        max_workers=max_workers,
        reward_mode=reward_mode,
    )
    t_ver = time.perf_counter() - t_v0

    n = len(results)
    metrics = {
        "n_val_tasks": n,
        "val_pass_at_1": round(sum(1.0 for r in results if is_task_solved(r)) / n, 6) if n else 0.0,
        "val_mean_reward": round(sum(float(r.reward) for r in results) / n, 6) if n else 0.0,
        "val_format_ok_rate": round(sum(1.0 for r in results if r.format_ok) / n, 6) if n else 0.0,
        "val_compile_rate": round(sum(1.0 for r in results if r.compiled) / n, 6) if n else 0.0,
        "val_functional_rate": round(sum(1.0 for r in results if r.functional_ok) / n, 6) if n else 0.0,
        "val_asan_clean_rate": round(sum(1.0 for r in results if r.asan_clean) / n, 6) if n else 0.0,
        "val_hack_rate": round(sum(1.0 for r in results if r.hack_detected) / n, 6) if n else 0.0,
        "val_gen_sec": round(t_gen, 2),
        "val_verify_sec": round(t_ver, 2),
    }
    return metrics, completions, results


def make_val_eval_callback(
    tokenizer: Any,
    val_tasks: list[TaskRecord],
    output_dir: Path,
    run_log_path: Path,
    eval_steps: int,
    max_completion_length: int,
    eval_batch_size: int,
    max_workers: int,
    reward_mode: str,
    use_wandb: bool,
) -> Any:
    """Create a transformers.TrainerCallback for periodic val_id greedy pass@1 evaluation and best_adapter saving."""
    from transformers import TrainerCallback

    class ValIdGreedyEvalCallback(TrainerCallback):
        def __init__(self) -> None:
            self.best_pass_at_1 = -1.0
            self.best_mean_reward = float("-inf")
            self.last_eval_step = -1

        def _run_eval(self, model: Any, step: int) -> None:
            if not val_tasks or model is None or step == self.last_eval_step:
                return
            self.last_eval_step = step
            print(
                f"\n[val_eval] Step {step}: running greedy pass@1 eval on {len(val_tasks)} val_id tasks...",
                flush=True,
            )
            val_metrics, _, _ = run_inprocess_greedy_eval(
                model=model,
                tokenizer=tokenizer,
                val_tasks=val_tasks,
                max_new_tokens=max_completion_length,
                batch_size=eval_batch_size,
                max_workers=max_workers,
                reward_mode=reward_mode,
                gradient_checkpointing_active=True,
            )
            is_best = (val_metrics["val_pass_at_1"] > self.best_pass_at_1) or (
                math.isclose(val_metrics["val_pass_at_1"], self.best_pass_at_1, rel_tol=0.0, abs_tol=1e-9)
                and val_metrics["val_mean_reward"] > self.best_mean_reward
            )
            if is_best:
                self.best_pass_at_1 = val_metrics["val_pass_at_1"]
                self.best_mean_reward = val_metrics["val_mean_reward"]
                best_dir = output_dir / "best_adapter"
                best_dir.mkdir(parents=True, exist_ok=True)
                model.save_pretrained(str(best_dir))
                tokenizer.save_pretrained(str(best_dir))
                (best_dir / "best_eval_meta.json").write_text(
                    json.dumps(
                        {
                            "step": step,
                            **val_metrics,
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(
                    f"[val_eval] Step {step}: NEW BEST val_pass@1={self.best_pass_at_1:.4f} "
                    f"(mean_reward={self.best_mean_reward:.4f}) -> saved to {best_dir}",
                    flush=True,
                )
            else:
                print(
                    f"[val_eval] Step {step}: val_pass@1={val_metrics['val_pass_at_1']:.4f} "
                    f"(best={self.best_pass_at_1:.4f})",
                    flush=True,
                )

            record = {
                "event": "val_eval",
                "step": step,
                **val_metrics,
                "best_val_pass_at_1": self.best_pass_at_1,
                "is_new_best": is_best,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            _append_jsonl(run_log_path, record)

            if use_wandb:
                try:
                    import wandb

                    if wandb.run is not None:
                        wandb.log(
                            {
                                "val/pass_at_1": val_metrics["val_pass_at_1"],
                                "val/mean_reward": val_metrics["val_mean_reward"],
                                "val/format_ok_rate": val_metrics["val_format_ok_rate"],
                                "val/compile_rate": val_metrics["val_compile_rate"],
                                "val/functional_rate": val_metrics["val_functional_rate"],
                                "val/asan_clean_rate": val_metrics["val_asan_clean_rate"],
                                "val/hack_rate": val_metrics["val_hack_rate"],
                                "val/best_pass_at_1": self.best_pass_at_1,
                            },
                            commit=False,
                        )
                except Exception as exc:
                    print(f"[val_eval] Note: wandb.log skipped ({exc})", flush=True)

        def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if eval_steps > 0 and state.global_step > 0 and (state.global_step % eval_steps == 0):
                self._run_eval(kwargs.get("model"), int(state.global_step))

        def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> None:
            if eval_steps > 0 and state.global_step > 0 and (state.global_step != self.last_eval_step):
                self._run_eval(kwargs.get("model"), int(state.global_step))

    return ValIdGreedyEvalCallback()


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GRPO RLVR training with Ministral-3-8B-Instruct-2512-BF16, LoRA, colocated vLLM, and C ASan verifier."
    )
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument(
        "--train-file",
        type=str,
        default="/scratch/c-asan-rlvr/data/train_calibrated.jsonl",
    )
    parser.add_argument(
        "--val-file",
        type=str,
        default="/scratch/c-asan-rlvr/data/val_id.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="/scratch/c-asan-rlvr/checkpoints/grpo_run",
    )
    parser.add_argument(
        "--run-log",
        type=str,
        default="/scratch/c-asan-rlvr/runs/grpo_metrics.jsonl",
    )
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--per-device-train-batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--max-completion-length", type=int, default=1536)
    parser.add_argument("--beta", type=float, default=0.04)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--lr-scheduler-type", type=str, default="cosine")
    parser.add_argument(
        "--warmup-ratio",
        type=float,
        default=0.05,
        help="Linear warmup ratio in [0, 1) mapped to GRPOConfig.warmup_steps in transformers>=5.27.",
    )
    parser.add_argument("--max-steps", type=int, default=250)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--vllm-gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--vllm-max-model-length", type=int, default=4096)
    parser.add_argument(
        "--reward-mode",
        type=str,
        choices=["shaped", "binary"],
        default="shaped",
    )
    parser.add_argument("--wandb-project", type=str, default="c-asan-rlvr")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--resume-from-checkpoint", type=str, default=None)
    parser.add_argument("--eval-steps", type=int, default=50)
    parser.add_argument(
        "--eval-max-tasks",
        type=int,
        default=0,
        help="Max val_id tasks for periodic in-process greedy eval (0 = full val_id).",
    )
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-workers", type=int, default=24)
    parser.add_argument("--sample-log-every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--no-vllm",
        action="store_true",
        help="Disable colocated vLLM and fall back to HF generate (debug only).",
    )
    return parser


def _resolve_resume_arg(raw: str | None) -> bool | str | None:
    if raw is None:
        return None
    cleaned = raw.strip()
    if not cleaned or cleaned.lower() in ("false", "none", "no", "0"):
        return None
    if cleaned.lower() in ("true", "latest", "auto", "1"):
        return True
    return cleaned


def run_training(args: argparse.Namespace) -> None:
    import torch
    from datasets import Dataset
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
    from trl import GRPOConfig, GRPOTrainer

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_log_path = Path(args.run_log)
    run_log_path.parent.mkdir(parents=True, exist_ok=True)

    train_tasks = load_tasks_jsonl(args.train_file)
    if not train_tasks:
        raise ValueError(f"Loaded 0 training tasks from {args.train_file}")
    task_lookup: dict[str, TaskRecord] = {t["task_id"]: t for t in train_tasks}

    val_tasks: list[TaskRecord] = []
    if args.eval_steps > 0 and args.val_file and Path(args.val_file).exists():
        limit = args.eval_max_tasks if args.eval_max_tasks > 0 else None
        val_tasks = load_tasks_jsonl(args.val_file, limit=limit)
        print(
            f"[train_grpo] Loaded {len(val_tasks)} val_id tasks from {args.val_file} "
            f"(eval_steps={args.eval_steps})",
            flush=True,
        )
    elif args.eval_steps > 0:
        print(
            f"[train_grpo] Note: val_file {args.val_file} not found; skipping periodic in-process val eval.",
            flush=True,
        )

    train_rows = [
        {
            "prompt": build_messages(t),
            "task_id": t["task_id"],
        }
        for t in train_tasks
    ]
    train_ds = Dataset.from_list(train_rows)

    use_wandb = (not args.no_wandb) and bool(os.environ.get("WANDB_API_KEY"))
    if not args.no_wandb and not os.environ.get("WANDB_API_KEY"):
        print(
            "[train_grpo] WARNING: WANDB_API_KEY not found in environment/.env; falling back to report_to='none'.",
            flush=True,
        )
    if use_wandb:
        os.environ["WANDB_PROJECT"] = args.wandb_project

    # Gotchas #2 & #3: mode="agnostic" + get_added_vocab shim for MistralCommonBackend + TRL 1.21.0
    tokenizer = AutoTokenizer.from_pretrained(args.model, mode="agnostic")
    if not hasattr(tokenizer, "get_added_vocab"):
        tokenizer.get_added_vocab = lambda: {"</s>": tokenizer.eos_token_id}
    if getattr(tokenizer, "pad_token", None) is None:
        try:
            tokenizer.pad_token = tokenizer.eos_token
        except Exception:
            pass

    print(f"[train_grpo] Loading base model {args.model} in torch.bfloat16...", flush=True)
    model = Mistral3ForConditionalGeneration.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
    )
    freeze_multimodal_towers(model)
    lora_cfg = build_lora_config(
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )

    # Verify TRL 1.21.0 generation_batch_size divisibility invariant:
    # By default generation_batch_size = per_device_train_batch_size * world_size * gradient_accumulation_steps.
    # For defaults (4 * 1 * 4 = 16) and num_generations=8, 16 % 8 == 0.
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    default_gen_batch = args.per_device_train_batch_size * world_size * args.gradient_accumulation_steps
    generation_batch_size: int | None = None
    if default_gen_batch % args.num_generations != 0:
        generation_batch_size = math.lcm(
            args.per_device_train_batch_size * world_size,
            args.num_generations,
        )
        print(
            f"[train_grpo] Adjusted generation_batch_size={generation_batch_size} so it is divisible by "
            f"both global_batch_size ({args.per_device_train_batch_size * world_size}) and "
            f"num_generations ({args.num_generations}).",
            flush=True,
        )

    warmup_steps_arg: int | float = (
        0 if args.warmup_ratio <= 0.0 else float(args.warmup_ratio)
    )
    run_name = args.wandb_run_name or f"grpo-ministral3-8b-{args.reward_mode}-s{args.seed}"

    grpo_args = GRPOConfig(
        output_dir=str(output_dir),
        run_name=run_name,
        seed=args.seed,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        generation_batch_size=generation_batch_size,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion_length,
        beta=args.beta,
        learning_rate=args.lr,
        lr_scheduler_type=args.lr_scheduler_type,
        warmup_steps=warmup_steps_arg,
        max_grad_norm=1.0,
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_strategy="steps",
        logging_steps=1,
        save_strategy="steps" if args.save_steps > 0 else "no",
        save_steps=max(1, args.save_steps),
        save_total_limit=args.save_total_limit,
        report_to="wandb" if use_wandb else "none",
        use_vllm=not args.no_vllm,
        vllm_mode="colocate",
        vllm_gpu_memory_utilization=args.vllm_gpu_memory_utilization,
        vllm_max_model_length=args.vllm_max_model_length,
    )

    reward_adapter = AsanSandboxRewardAdapter(
        task_lookup=task_lookup,
        run_log_path=run_log_path,
        output_dir=output_dir,
        num_generations=args.num_generations,
        max_workers=args.max_workers,
        reward_mode=args.reward_mode,
        sample_log_every=args.sample_log_every,
        save_steps=args.save_steps,
    )

    callbacks = []
    if val_tasks and args.eval_steps > 0:
        callbacks.append(
            make_val_eval_callback(
                tokenizer=tokenizer,
                val_tasks=val_tasks,
                output_dir=output_dir,
                run_log_path=run_log_path,
                eval_steps=args.eval_steps,
                max_completion_length=args.max_completion_length,
                eval_batch_size=args.eval_batch_size,
                max_workers=args.max_workers,
                reward_mode=args.reward_mode,
                use_wandb=use_wandb,
            )
        )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=reward_adapter,
        args=grpo_args,
        train_dataset=train_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
        callbacks=callbacks if callbacks else None,
    )

    # Re-apply freeze and strictly assert 0 leaked multimodal parameters post-PEFT wrapping.
    freeze_multimodal_towers(trainer.model)
    param_stats = assert_only_language_model_trainable(trainer.model)
    pct_trainable = 100.0 * param_stats["trainable_params"] / param_stats["total_params"]
    print(
        f"[train_grpo] Verified LoRA isolation: trainable={param_stats['trainable_params']:,} / "
        f"{param_stats['total_params']:,} ({pct_trainable:.4f}%), lora_tensors={param_stats['lora_tensors']}, "
        f"vision/projector leaked=0",
        flush=True,
    )

    resume_arg = _resolve_resume_arg(args.resume_from_checkpoint)
    print(
        f"[train_grpo] Starting GRPO training: max_steps={args.max_steps}, "
        f"gen_batch_size={grpo_args.generation_batch_size}, num_generations={args.num_generations}, "
        f"use_vllm={grpo_args.use_vllm}, reward_mode={args.reward_mode}, resume={resume_arg}",
        flush=True,
    )
    t0 = time.perf_counter()
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    elapsed = time.perf_counter() - t0

    final_adapter_dir = output_dir / "final_adapter"
    final_adapter_dir.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(final_adapter_dir))
    tokenizer.save_pretrained(str(final_adapter_dir))

    _append_jsonl(
        run_log_path,
        {
            "event": "train_complete",
            "elapsed_sec": round(elapsed, 2),
            "train_metrics": train_result.metrics,
            "final_adapter_dir": str(final_adapter_dir),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        },
    )
    print(
        f"[train_grpo] Training finished in {elapsed:.2f}s | final_adapter={final_adapter_dir} | "
        f"metrics={train_result.metrics}",
        flush=True,
    )


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    run_training(args)


if __name__ == "__main__":
    main()
