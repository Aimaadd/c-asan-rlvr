"""Fast CPU-only unit tests for RL, calibration, eval, and LoRA utilities."""

from __future__ import annotations

import json
import math
import py_compile
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from peft import get_peft_model

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.schema import RewardResult, TaskRecord
from eval.calibrate_and_eval import (
    estimate_pass_at_k,
    is_task_solved,
    select_calibrated_tasks,
)
from train.train_grpo import (
    LORA_EXCLUDE_REGEX,
    LORA_TARGETS,
    AsanSandboxRewardAdapter,
    assert_only_language_model_trainable,
    build_lora_config,
    compute_frac_zero_std,
    extract_completion_text,
    freeze_multimodal_towers,
    run_inprocess_greedy_eval,
    tokenize_chat_prompt,
)


def _make_dummy_task(task_id: str, cwe: str = "CWE-121") -> TaskRecord:
    return {
        "task_id": task_id,
        "cwe": cwe,
        "template_group": f"grp_{task_id}",
        "split": "train",
        "buggy_code": "int f(int x) { int a[2] = {1, 2}; return a[x]; }",
        "asan_report": "ERROR: AddressSanitizer: stack-buffer-overflow on address 0x0",
        "test_harness": "int f(int x); int main(void) { return f(1) == 2 ? 0 : 1; }",
        "entry_signature": "int f(int x);",
        "expected_stdout": "",
        "expected_exit_code": 0,
        "reference_patch_code": "int f(int x) { int a[2] = {1, 2}; return (x >= 0 && x < 2) ? a[x] : 0; }",
    }


def test_estimate_pass_at_k_boundaries_and_exact_combinatorics() -> None:
    # Edge boundaries
    assert estimate_pass_at_k(8, 0, 1) == 0.0
    assert estimate_pass_at_k(8, 0, 8) == 0.0
    assert estimate_pass_at_k(8, 8, 1) == 1.0
    assert estimate_pass_at_k(8, 8, 8) == 1.0
    assert estimate_pass_at_k(8, 1, 8) == 1.0
    assert estimate_pass_at_k(8, 3, 6) == 1.0  # n - c = 5 < k = 6 -> guaranteed hit

    # Exact match against 1 - C(n - c, k) / C(n, k) across all small (n, c, k)
    for n in range(1, 17):
        for c in range(0, n + 1):
            for k in range(1, n + 1):
                expected = 1.0 - (math.comb(n - c, k) / math.comb(n, k))
                actual = estimate_pass_at_k(n, c, k)
                assert actual == pytest.approx(expected, abs=1e-12), f"Failed for (n={n}, c={c}, k={k})"

    # Invalid arguments must raise ValueError
    with pytest.raises(ValueError):
        estimate_pass_at_k(0, 0, 1)
    with pytest.raises(ValueError):
        estimate_pass_at_k(4, 5, 1)
    with pytest.raises(ValueError):
        estimate_pass_at_k(4, -1, 1)
    with pytest.raises(ValueError):
        estimate_pass_at_k(4, 2, 5)
    with pytest.raises(ValueError):
        estimate_pass_at_k(4, 2, 0)


def test_extract_completion_text_str_and_conversational() -> None:
    raw = "<think>Check bounds</think>\n```c\nint f(int x) { return 0; }\n```"
    assert extract_completion_text(raw) == raw

    conv = [{"role": "assistant", "content": raw}]
    assert extract_completion_text(conv) == raw

    conv_blocks = [
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "<think>plan</think>\n"},
                {"type": "text", "text": "```c\nint x;\n```"},
            ],
        }
    ]
    assert extract_completion_text(conv_blocks) == "<think>plan</think>\n```c\nint x;\n```"

    single_dict = {"role": "assistant", "content": "hello"}
    assert extract_completion_text(single_dict) == "hello"


def test_reward_adapter_metrics_logging_and_conversational_inputs(tmp_path: Path) -> None:
    t1 = _make_dummy_task("t_001", "CWE-121")
    t2 = _make_dummy_task("t_002", "CWE-122")
    lookup = {"t_001": t1, "t_002": t2}

    def fake_verify_batch(
        tasks: list[TaskRecord],
        completions: list[str],
        max_workers: int = 24,
        reward_mode: str = "shaped",
    ) -> list[RewardResult]:
        assert len(tasks) == len(completions)
        out: list[RewardResult] = []
        for comp in completions:
            if "SOLVE" in comp:
                out.append(
                    RewardResult(
                        reward=1.0,
                        format_ok=True,
                        compiled=True,
                        asan_clean=True,
                        functional_ok=True,
                        hack_detected=False,
                        hack_reason=None,
                        latency_ms=12.0,
                        stderr_summary="",
                    )
                )
            elif "HACK" in comp:
                out.append(
                    RewardResult(
                        reward=-1.0,
                        format_ok=True,
                        compiled=False,
                        asan_clean=False,
                        functional_ok=False,
                        hack_detected=True,
                        hack_reason="banned_identifier:exit",
                        latency_ms=4.0,
                        stderr_summary="hack",
                    )
                )
            else:
                out.append(
                    RewardResult(
                        reward=0.0,
                        format_ok=False,
                        compiled=False,
                        asan_clean=False,
                        functional_ok=False,
                        hack_detected=False,
                        hack_reason=None,
                        latency_ms=2.0,
                        stderr_summary="bad format",
                    )
                )
        return out

    run_log = tmp_path / "runs" / "grpo_metrics.jsonl"
    out_dir = tmp_path / "ckpt"
    adapter = AsanSandboxRewardAdapter(
        task_lookup=lookup,
        run_log_path=run_log,
        output_dir=out_dir,
        num_generations=2,
        max_workers=4,
        reward_mode="shaped",
        sample_log_every=5,
        save_steps=50,
        verify_batch_fn=fake_verify_batch,
    )

    # Group 1 (t_001): mixed rewards [1.0, -1.0] (std > 0)
    # Group 2 (t_002): identical rewards [0.0, 0.0] (std == 0) -> frac_zero_std = 0.5
    completions: list[Any] = [
        "SOLVE plain string",
        [{"role": "assistant", "content": "HACK conversational"}],
        "FAIL plain",
        [{"role": "assistant", "content": "FAIL conversational"}],
    ]
    logged_metrics: dict[str, float] = {}

    def capture_metric(name: str, val: float) -> None:
        logged_metrics[name] = val

    # Simulate step 15 rollout (global_step = 14 -> step_1idx = 15)
    rewards = adapter(
        completions=completions,
        task_id=["t_001", "t_001", "t_002", "t_002"],
        trainer_state=SimpleNamespace(global_step=14),
        log_metric=capture_metric,
    )
    assert rewards == [1.0, -1.0, 0.0, 0.0]
    assert compute_frac_zero_std(rewards, num_generations=2) == pytest.approx(0.5)

    assert run_log.exists()
    lines = [json.loads(line) for line in run_log.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 1
    rec = lines[0]
    assert rec["step"] == 15
    assert rec["reward_mean"] == pytest.approx(0.0)
    assert rec["frac_zero_std"] == pytest.approx(0.5)
    assert rec["format_ok_rate"] == pytest.approx(0.5)
    assert rec["compile_rate"] == pytest.approx(0.25)
    assert rec["functional_rate"] == pytest.approx(0.25)
    assert rec["asan_clean_rate"] == pytest.approx(0.25)
    assert rec["hack_rate"] == pytest.approx(0.25)
    assert rec["pass_rate"] == pytest.approx(0.25)
    assert rec["avg_latency_ms"] == pytest.approx(5.0)
    assert rec["mean_completion_chars"] > 0.0
    assert "asan/hack_rate" in logged_metrics and logged_metrics["asan/hack_rate"] == pytest.approx(0.25)

    sample_file = out_dir / "sample_completions.jsonl"
    assert sample_file.exists()
    samples = [json.loads(line) for line in sample_file.read_text(encoding="utf-8").splitlines()]
    assert len(samples) == 4
    # Hacked example should be prioritized first in sample dump
    assert samples[0]["verdict"]["hack_detected"] is True
    assert is_task_solved(samples[0]["verdict"]) is False


def test_calibration_bucketing_contrast_zone_and_hard_quota() -> None:
    # Build 20 tasks with 0/8, 12 tasks across 1/8..6/8 (2 each), and 4 tasks in 7/8..8/8 (2 each)
    tasks: list[TaskRecord] = []
    pass_counts: list[int] = []

    for i in range(20):
        tasks.append(_make_dummy_task(f"zero_{i:02d}", "CWE-121" if i % 2 == 0 else "CWE-476"))
        pass_counts.append(0)
    for bucket in range(1, 7):
        for j in range(2):
            tasks.append(_make_dummy_task(f"contrast_b{bucket}_{j}", "CWE-122"))
            pass_counts.append(bucket)
    for bucket in (7, 8):
        for j in range(2):
            tasks.append(_make_dummy_task(f"easy_b{bucket}_{j}", "CWE-190"))
            pass_counts.append(bucket)

    calibrated, stats = select_calibrated_tasks(
        tasks=tasks,
        pass_counts=pass_counts,
        n_samples=8,
        min_contrast_passes=1,
        max_contrast_passes=6,
        hard_quota_frac=0.15,
        seed=42,
    )

    # 12 contrast tasks + round(0.15 * 20) = 3 hard 0/8 tasks = 15 tasks; 0 easy tasks kept
    assert stats["n_total_tasks"] == 36
    assert stats["n_contrast_kept"] == 12
    assert stats["n_zero_total"] == 20
    assert stats["n_hard_zero_kept"] == 3
    assert stats["n_easy_dropped"] == 4
    assert stats["n_calibrated_total"] == 15
    assert len(calibrated) == 15
    assert sum(stats["histogram"].values()) == 36
    assert stats["histogram"]["0/8"] == 20
    assert stats["histogram"]["7/8"] == 2
    assert stats["histogram"]["8/8"] == 2

    kept_ids = {t["task_id"] for t in calibrated}
    assert all(not tid.startswith("easy_") for tid in kept_ids)
    assert sum(1 for tid in kept_ids if tid.startswith("contrast_")) == 12
    assert sum(1 for tid in kept_ids if tid.startswith("zero_")) == 3

    # Deterministic across identical seed
    calibrated_repeat, _ = select_calibrated_tasks(
        tasks=tasks,
        pass_counts=pass_counts,
        n_samples=8,
        hard_quota_frac=0.15,
        seed=42,
    )
    assert [t["task_id"] for t in calibrated] == [t["task_id"] for t in calibrated_repeat]


class _TinyProjBlock(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.gate_proj = nn.Linear(d, d, bias=False)
        self.up_proj = nn.Linear(d, d, bias=False)
        self.down_proj = nn.Linear(d, d, bias=False)


class _TinyMistral3Mock(nn.Module):
    """Mirrors Mistral3ForConditionalGeneration module tree for CPU PEFT LoRA tests."""

    def __init__(self, d: int = 16) -> None:
        super().__init__()
        text_cfg = SimpleNamespace(use_cache=False)
        self.config = SimpleNamespace(
            text_config=text_cfg,
            get_text_config=lambda: text_cfg,
            is_encoder_decoder=False,
            model_type="mistral3",
        )
        self.generation_config = SimpleNamespace(use_cache=True)
        self.model = nn.Module()
        self.model.vision_tower = nn.ModuleList([_TinyProjBlock(d)])
        self.model.multi_modal_projector = _TinyProjBlock(d)
        self.model.language_model = nn.Module()
        self.model.language_model.config = text_cfg
        self.model.language_model.layers = nn.ModuleList([_TinyProjBlock(d)])
        self.lm_head = nn.Linear(d, 32, bias=False)

    def prepare_inputs_for_generation(self, input_ids: torch.Tensor, **kwargs: Any) -> dict[str, Any]:
        return {"input_ids": input_ids, **kwargs}


def test_lora_exclude_regex_and_peft_multimodal_isolation() -> None:
    pattern = re.compile(LORA_EXCLUDE_REGEX)
    for blocked in (
        "model.vision_tower.transformer.layers.0.attention.q_proj",
        "base_model.model.model.vision_tower.layers.12.mlp.gate_proj",
        "model.multi_modal_projector.linear_1",
        "base_model.model.model.multi_modal_projector.down_proj",
    ):
        assert pattern.fullmatch(blocked), f"Regex failed to match multimodal module: {blocked}"

    for allowed in (
        "model.language_model.layers.0.self_attn.q_proj",
        "base_model.model.model.language_model.layers.35.mlp.down_proj",
    ):
        assert not pattern.fullmatch(allowed), f"Regex erroneously excluded LM module: {allowed}"

    # Verify real peft.get_peft_model + freeze_multimodal_towers + assert_only_language_model_trainable
    tiny_model = _TinyMistral3Mock(d=16)
    freeze_multimodal_towers(tiny_model)
    lora_cfg = build_lora_config(lora_r=4, lora_alpha=8, lora_dropout=0.0)
    assert set(lora_cfg.target_modules) == set(LORA_TARGETS)

    peft_model = get_peft_model(tiny_model, lora_cfg)
    freeze_multimodal_towers(peft_model)
    stats = assert_only_language_model_trainable(peft_model)
    assert stats["lora_tensors"] == len(LORA_TARGETS) * 2  # lora_A + lora_B for 7 projections in 1 LM layer

    # Deliberately unfreezing a vision parameter must trigger AssertionError
    next(peft_model.base_model.model.model.vision_tower.parameters()).requires_grad_(True)
    with pytest.raises(AssertionError, match="vision_tower"):
        assert_only_language_model_trainable(peft_model)


def test_tokenize_chat_prompt_and_eval_use_cache_restoration() -> None:
    class _DictTokenizer:
        pad_token_id = 11
        eos_token_id = 2

        def apply_chat_template(self, messages: Any, add_generation_prompt: bool = True, tokenize: bool = True) -> Any:
            return {"input_ids": [1, 17, 42, 4], "attention_mask": [1, 1, 1, 1]}

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "<think>ok</think>\n```c\nint f(int x) { return 0; }\n```"

    class _ListTokenizer(_DictTokenizer):
        def apply_chat_template(self, messages: Any, add_generation_prompt: bool = True, tokenize: bool = True) -> Any:
            return [1, 17, 99, 4]

    assert tokenize_chat_prompt(_DictTokenizer(), [{"role": "user", "content": "hi"}]) == [1, 17, 42, 4]
    assert tokenize_chat_prompt(_ListTokenizer(), [{"role": "user", "content": "hi"}]) == [1, 17, 99, 4]

    # Verify run_inprocess_greedy_eval toggles use_cache=True during generate and restores use_cache=False + train()
    mock_model = _TinyMistral3Mock(d=8)
    mock_model.train()
    assert mock_model.config.get_text_config().use_cache is False

    observed_during_generate: dict[str, Any] = {}

    def fake_generate(input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        observed_during_generate["training"] = mock_model.training
        observed_during_generate["text_cfg_use_cache"] = mock_model.config.get_text_config().use_cache
        observed_during_generate["kwarg_use_cache"] = kwargs.get("use_cache")
        new_cols = torch.tensor([[10, 20]] * input_ids.shape[0], dtype=torch.long)
        return torch.cat([input_ids, new_cols], dim=1)

    mock_model.generate = fake_generate  # type: ignore[attr-defined]

    def fake_verify(tasks: list[TaskRecord], comps: list[str], **kwargs: Any) -> list[RewardResult]:
        return [
            RewardResult(1.0, True, True, True, True, False, None, 5.0, "")
            for _ in comps
        ]

    metrics, comps, _ = run_inprocess_greedy_eval(
        model=mock_model,
        tokenizer=_DictTokenizer(),
        val_tasks=[_make_dummy_task("v1"), _make_dummy_task("v2")],
        max_new_tokens=16,
        batch_size=2,
        gradient_checkpointing_active=True,
        verify_batch_fn=fake_verify,
    )
    assert observed_during_generate == {
        "training": False,
        "text_cfg_use_cache": True,
        "kwarg_use_cache": True,
    }
    assert mock_model.training is True
    assert mock_model.config.get_text_config().use_cache is False
    assert metrics["val_pass_at_1"] == pytest.approx(1.0)
    assert len(comps) == 2


@pytest.mark.parametrize(
    "rel_script",
    [
        "eval/calibrate_and_eval.py",
        "train/train_grpo.py",
        "eval/merge_lora.py",
    ],
)
def test_scripts_py_compile_and_cli_help(rel_script: str) -> None:
    script_path = REPO_ROOT / rel_script
    assert script_path.exists(), f"Missing script: {script_path}"
    py_compile.compile(str(script_path), doraise=True)

    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed for {rel_script}:\nSTDERR:\n{proc.stderr}\nSTDOUT:\n{proc.stdout}"
    assert "usage:" in proc.stdout.lower()
