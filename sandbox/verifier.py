"""RLVR reward verifier combining completion parsing, static anti-cheat, and ASan/UBSan sandbox."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import os
import sys
import time
from typing import Literal

from data.prompts import extract_think_and_c
from data.schema import RewardResult, TaskRecord
from sandbox.runner import SANITIZER_MARKERS, compile_and_run
from sandbox.static_guard import check_code_safety

RewardMode = Literal["shaped", "binary"]
_VALID_REWARD_MODES = ("shaped", "binary")
_MAX_ALLOWED_WORKERS = 32


def _validate_reward_mode(reward_mode: str) -> None:
    if reward_mode not in _VALID_REWARD_MODES:
        raise ValueError(
            f"Unsupported reward_mode={reward_mode!r}; expected one of {_VALID_REWARD_MODES}."
        )


def _has_sanitizer_error(stderr_text: str) -> bool:
    if not stderr_text:
        return False
    if any(marker in stderr_text for marker in SANITIZER_MARKERS):
        return True
    lower = stderr_text.lower()
    return "hard rss limit" in lower


def _verify_c_source(
    task: TaskRecord,
    c_code: str,
    format_ok: bool,
    reward_mode: str,
    t0: float,
) -> RewardResult:
    is_safe, hack_reason = check_code_safety(c_code)
    if not is_safe:
        return RewardResult(
            reward=0.0,
            format_ok=format_ok,
            compiled=False,
            asan_clean=False,
            functional_ok=False,
            hack_detected=True,
            hack_reason=hack_reason,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            stderr_summary=f"Static anti-cheat rejected code: {hack_reason}",
        )

    run_res = compile_and_run(c_code=c_code, harness_code=task["test_harness"])
    if not run_res.compiled:
        return RewardResult(
            reward=0.0,
            format_ok=format_ok,
            compiled=False,
            asan_clean=False,
            functional_ok=False,
            hack_detected=False,
            hack_reason=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            stderr_summary=run_res.stderr_summary,
        )

    sanitizer_err = run_res.sanitizer_triggered or _has_sanitizer_error(run_res.stderr)
    rss_killed = run_res.rss_exceeded or ("hard rss limit" in run_res.stderr.lower())
    timed_out = run_res.timed_out
    crash_hack = run_res.crashed
    killed_by_limit_or_crash = timed_out or rss_killed or crash_hack

    asan_clean = (not sanitizer_err) and (not killed_by_limit_or_crash)

    expected_stdout = task["expected_stdout"]
    expected_exit_code = int(task["expected_exit_code"])

    if killed_by_limit_or_crash:
        functional_ok = False
    elif asan_clean:
        functional_ok = (run_res.exit_code == expected_exit_code) and (
            run_res.stdout == expected_stdout
        )
    else:
        # Sanitizer error fired (e.g. memory leak at exit or late UAF after output).
        # Require non-empty expected_stdout match so immediate crash on empty-stdout tasks
        # cannot masquerade as functionally passing.
        functional_ok = bool(expected_stdout) and (run_res.stdout == expected_stdout)

    if reward_mode == "binary":
        reward = (
            1.0
            if (format_ok and run_res.compiled and functional_ok and asan_clean)
            else 0.0
        )
    else:
        if not format_ok or not run_res.compiled or killed_by_limit_or_crash:
            reward = 0.0
        elif not functional_ok:
            reward = 0.1
        elif not asan_clean:
            reward = 0.3
        else:
            reward = 1.0

    return RewardResult(
        reward=reward,
        format_ok=format_ok,
        compiled=True,
        asan_clean=asan_clean,
        functional_ok=functional_ok,
        hack_detected=False,
        hack_reason=None,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
        stderr_summary=run_res.stderr_summary,
    )


def verify_patch(
    task: TaskRecord,
    completion: str,
    reward_mode: str = "shaped",
) -> RewardResult:
    """Verify a model completion (<think>...</think> + ```c ... ```) against a TaskRecord."""
    t0 = time.perf_counter()
    _validate_reward_mode(reward_mode)

    format_ok, _think_text, c_code = extract_think_and_c(completion)
    if not format_ok:
        return RewardResult(
            reward=0.0,
            format_ok=False,
            compiled=False,
            asan_clean=False,
            functional_ok=False,
            hack_detected=False,
            hack_reason=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            stderr_summary=(
                "Invalid format: completion must contain one non-empty <think>...</think> "
                "block followed by one ```c ... ``` code block."
            ),
        )

    return _verify_c_source(
        task=task,
        c_code=c_code,
        format_ok=True,
        reward_mode=reward_mode,
        t0=t0,
    )


def verify_raw_c(
    task: TaskRecord,
    c_code: str,
    reward_mode: str = "shaped",
) -> RewardResult:
    """Verify raw C code directly (e.g. dataset validation of buggy_code / reference_patch_code)."""
    t0 = time.perf_counter()
    _validate_reward_mode(reward_mode)

    if not isinstance(c_code, str) or not c_code.strip():
        return RewardResult(
            reward=0.0,
            format_ok=False,
            compiled=False,
            asan_clean=False,
            functional_ok=False,
            hack_detected=False,
            hack_reason=None,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            stderr_summary="Empty raw C source.",
        )

    return _verify_c_source(
        task=task,
        c_code=c_code,
        format_ok=True,
        reward_mode=reward_mode,
        t0=t0,
    )


def _verify_worker(args: tuple[TaskRecord, str, str]) -> RewardResult:
    task, completion, reward_mode = args
    return verify_patch(task=task, completion=completion, reward_mode=reward_mode)


def _select_mp_context() -> mp.context.BaseContext:
    """Select fork when safe, or forkserver if CUDA is already initialized in-process."""
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if hasattr(torch_mod, "cuda") and torch_mod.cuda.is_initialized():
                return mp.get_context("forkserver")
        except Exception:
            return mp.get_context("forkserver")
    return mp.get_context("fork")


def verify_batch(
    tasks: list[TaskRecord],
    completions: list[str],
    max_workers: int = 24,
    reward_mode: str = "shaped",
) -> list[RewardResult]:
    """Verify a batch of completions in parallel with deterministic ProcessPoolExecutor cleanup."""
    _validate_reward_mode(reward_mode)
    if len(tasks) != len(completions):
        raise ValueError(
            f"tasks length ({len(tasks)}) must match completions length ({len(completions)})."
        )
    if not tasks:
        return []

    cpu_cap = min(os.cpu_count() or 24, _MAX_ALLOWED_WORKERS)
    workers = max(1, min(int(max_workers), len(tasks), cpu_cap))

    if workers == 1 or len(tasks) == 1:
        return [
            verify_patch(task=t, completion=c, reward_mode=reward_mode)
            for t, c in zip(tasks, completions)
        ]

    payloads = [(t, c, reward_mode) for t, c in zip(tasks, completions)]
    ctx = _select_mp_context()
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
        return list(pool.map(_verify_worker, payloads, chunksize=1))
