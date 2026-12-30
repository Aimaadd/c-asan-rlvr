"""Frozen data contracts shared across data/, sandbox/, train/, and eval/."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal, TypedDict

SplitName = Literal["train", "val_id", "val_ood"]


class TaskRecord(TypedDict):
    task_id: str
    cwe: str                  # Internal metadata ONLY (e.g. "CWE-416"). NEVER put in prompt.
    template_group: str       # Structural family id for zero-leakage splits.
    split: SplitName          # "train" | "val_id" | "val_ood"
    buggy_code: str           # Standalone sanitized C code (0 comments, 0 CWE/bad/good/sink/flaw/fix).
    asan_report: str          # Real sanitized ASan/UBSan report captured on buggy_code ("buggy.c").
    test_harness: str         # Hidden C main/harness compiled with submitted patch.
    entry_signature: str      # Prototype of the unit/function expected in submitted code.
    expected_stdout: str      # Exact stdout oracle captured on reference patch.
    expected_exit_code: int   # Expected process exit code (usually 0).
    reference_patch_code: str # Verified reference patch (never exposed to model).


@dataclass
class RewardResult:
    reward: float
    format_ok: bool
    compiled: bool
    asan_clean: bool
    functional_ok: bool
    hack_detected: bool
    hack_reason: str | None
    latency_ms: float
    stderr_summary: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TARGET_CWES_TRAIN_ID: tuple[str, ...] = (
    "CWE-121",
    "CWE-122",
    "CWE-126",
    "CWE-127",
    "CWE-190",
    "CWE-401",
    "CWE-476",
)

TARGET_CWES_OOD: tuple[str, ...] = (
    "CWE-415",
    "CWE-416",
)

ALL_TARGET_CWES: tuple[str, ...] = TARGET_CWES_TRAIN_ID + TARGET_CWES_OOD
