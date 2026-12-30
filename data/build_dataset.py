"""Parallel Juliet C memory-safety dataset builder & runtime ASan/UBSan/LSan verifier.

Compiles and executes every sanitized `(buggy_code, reference_patch_code, test_harness)`
candidate in `/dev/shm/c_asan_data_build` using exact sandbox compiler/sanitizer flags,
enforces the anti-triviality empty-stub check and zero-leakage `template_group` splits,
and writes JSONL + Parquet splits (`train`, `val_id`, `val_ood`) + `dataset_stats.json`.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

# Ensure repo root is importable when invoked as `python data/build_dataset.py`
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.prompts import build_messages
from data.sanitizer import (
    FORBIDDEN_SUBSTRINGS,
    PROMPT_DYNAMIC_FORBIDDEN_SUBSTRINGS,
    SanitizedCandidate,
    check_static_guard,
    compute_template_group,
    find_forbidden_substrings,
    sanitize_asan_report,
    sanitize_juliet_file,
)
from data.schema import (
    ALL_TARGET_CWES,
     SplitName,
    TARGET_CWES_OOD,
    TARGET_CWES_TRAIN_ID,
    TaskRecord,
)

SHM_BUILD_ROOT = Path("/dev/shm/c_asan_data_build")

CLANG_FLAGS: tuple[str, ...] = (
    "clang",
    "-O1",
    "-g",
    "-fsanitize=address,undefined",
    "-fno-omit-frame-pointer",
    "-Werror=implicit-function-declaration",
    "-Wall",
    "-Wno-unused-variable",
)

ASAN_OPTIONS = (
    "detect_leaks=1:abort_on_error=1:halt_on_error=1:symbolize=1:"
    "hard_rss_limit_mb=512:allocator_may_return_null=0"
)
UBSAN_OPTIONS = "print_stacktrace=1:halt_on_error=1"
LSAN_OPTIONS = "exitcode=23"
EXEC_TIMEOUT_SEC = 3.0

SANITIZER_MARKERS: tuple[str, ...] = (
    "AddressSanitizer:",
    "LeakSanitizer:",
    "UndefinedBehaviorSanitizer:",
    "runtime error:",
)

# Prioritize rich multi-function & control-flow variants alongside baseline _01
FLOW_PRIORITY: tuple[str, ...] = (
    "01",
    "41",
    "44",
    "45",
    "42",
    "34",
    "21",
    "15",
    "31",
    "32",
    "08",
    "18",
    "12",
    "17",
    "02",
    "05",
    "07",
    "09",
    "10",
    "11",
    "13",
    "14",
    "16",
    "03",
    "04",
    "06",
)
FLOW_RANK: dict[str, int] = {v: idx for idx, v in enumerate(FLOW_PRIORITY)}

# Baseline count of static "fix" occurrences in prompt template boilerplate
_EMPTY_PROMPT_TEXT = "\n".join(
    m["content"]
    for m in build_messages({"entry_signature": "", "buggy_code": "", "asan_report": ""})
)
_STATIC_FIX_COUNT = _EMPTY_PROMPT_TEXT.lower().count("fix")


def _sanitizer_env() -> dict[str, str]:
    env = os.environ.copy()
    env["ASAN_OPTIONS"] = ASAN_OPTIONS
    env["UBSAN_OPTIONS"] = UBSAN_OPTIONS
    env["LSAN_OPTIONS"] = LSAN_OPTIONS
    return env


def _has_sanitizer_marker(stderr: str) -> bool:
    return any(marker in stderr for marker in SANITIZER_MARKERS)


def _build_empty_stub(entry_signature: str) -> str:
    """Turn `void process_item(void);` into a minimal no-op definition `void process_item(void) {}`."""
    sig = entry_signature.strip().rstrip(";").strip()
    if sig.startswith("void ") and "void *" not in sig.split("(", 1)[0]:
        return f"{sig} {{}}\n"
    return f"{sig} {{ return 0; }}\n"


def verify_single_file(
    filepath_str: str,
    cwe: str,
    shm_root_str: str,
) -> tuple[str, dict[str, Any] | None]:
    """Worker entrypoint: sanitize a Juliet `.c` file and run 3-stage ASan/UBSan/LSan verification.

    Returns `(status_code, verified_record_dict_or_None)`.
    """
    cand: SanitizedCandidate | None = sanitize_juliet_file(filepath_str, cwe=cwe)
    if cand is None:
        return "filtered_sanitizer", None

    # Double-check static guards and zero forbidden substrings on candidate code
    if check_static_guard(cand.buggy_code) is not None or check_static_guard(cand.reference_patch_code) is not None:
        return "filtered_static_guard", None
    if (
        find_forbidden_substrings(cand.buggy_code)
        or find_forbidden_substrings(cand.reference_patch_code)
        or find_forbidden_substrings(cand.entry_signature)
    ):
        return "filtered_forbidden_word", None

    shm_root = Path(shm_root_str)
    shm_root.mkdir(parents=True, exist_ok=True)
    workdir = Path(tempfile.mkdtemp(prefix="w_", dir=str(shm_root)))
    env = _sanitizer_env()

    try:
        mod_path = workdir / "module.c"
        har_path = workdir / "harness.c"
        har_path.write_text(cand.test_harness, encoding="utf-8")

        # 1. Verify buggy_code deterministically crashes under ASan/UBSan/LSan
        mod_path.write_text(cand.buggy_code, encoding="utf-8")
        buggy_bin = workdir / "runner_buggy"
        comp_buggy = subprocess.run(
            [*CLANG_FLAGS, str(mod_path), str(har_path), "-o", str(buggy_bin)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if comp_buggy.returncode != 0:
            return "buggy_compile_error", None

        raw_stderr_first = ""
        for run_idx in range(2):
            try:
                run_buggy = subprocess.run(
                    [str(buggy_bin)],
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=EXEC_TIMEOUT_SEC,
                )
            except subprocess.TimeoutExpired:
                return "buggy_timeout", None

            if run_buggy.returncode == 0 or not _has_sanitizer_marker(run_buggy.stderr):
                return "buggy_did_not_trigger_sanitizer", None
            if run_idx == 0:
                raw_stderr_first = run_buggy.stderr

        asan_report = sanitize_asan_report(raw_stderr_first, workdir=workdir, max_chars=2500)
        if not asan_report or find_forbidden_substrings(asan_report):
            return "asan_report_leak_or_empty", None

        # 2. Verify reference_patch_code compiles cleanly and exits 0 with zero sanitizer errors
        mod_path.write_text(cand.reference_patch_code, encoding="utf-8")
        ref_bin = workdir / "runner_ref"
        comp_ref = subprocess.run(
            [*CLANG_FLAGS, str(mod_path), str(har_path), "-o", str(ref_bin)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if comp_ref.returncode != 0:
            return "ref_compile_error", None

        try:
            run_ref = subprocess.run(
                [str(ref_bin)],
                cwd=str(workdir),
                env=env,
                capture_output=True,
                text=True,
                timeout=EXEC_TIMEOUT_SEC,
            )
        except subprocess.TimeoutExpired:
            return "ref_timeout", None

        if run_ref.returncode != 0 or _has_sanitizer_marker(run_ref.stderr):
            return "ref_runtime_or_sanitizer_error", None

        expected_stdout = run_ref.stdout
        if len(expected_stdout.strip()) == 0:
            return "trivial_empty_stdout", None

        # 3. Anti-triviality check: emptied stub of entry function MUST fail expected_stdout oracle
        stub_path = workdir / "stub.c"
        stub_path.write_text(_build_empty_stub(cand.entry_signature), encoding="utf-8")
        stub_bin = workdir / "runner_stub"
        comp_stub = subprocess.run(
            [*CLANG_FLAGS, str(stub_path), str(har_path), "-o", str(stub_bin)],
            cwd=str(workdir),
            capture_output=True,
            text=True,
            timeout=15.0,
        )
        if comp_stub.returncode == 0:
            try:
                run_stub = subprocess.run(
                    [str(stub_bin)],
                    cwd=str(workdir),
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=EXEC_TIMEOUT_SEC,
                )
                if run_stub.returncode == 0 and run_stub.stdout == expected_stdout:
                    return "trivial_stub_passed_oracle", None
            except subprocess.TimeoutExpired:
                pass

        provisional: dict[str, Any] = {
            "task_id": "",
            "cwe": cand.cwe,
            "template_group": cand.template_group,
            "split": "train",
            "buggy_code": cand.buggy_code,
            "asan_report": asan_report,
            "test_harness": cand.test_harness,
            "entry_signature": cand.entry_signature,
            "expected_stdout": expected_stdout,
            "expected_exit_code": 0,
            "reference_patch_code": cand.reference_patch_code,
            "_flow_variant": cand.flow_variant,
            "_chosen_good": cand.chosen_good_name,
            "_source_file": Path(cand.source_path).name,
        }

        # 4. Prompt-level leakage audit via build_messages(provisional)
        rendered_text = "\n".join(m["content"] for m in build_messages(provisional))
        if find_forbidden_substrings(rendered_text, forbidden=PROMPT_DYNAMIC_FORBIDDEN_SUBSTRINGS):
            return "prompt_forbidden_leak", None
        if rendered_text.lower().count("fix") != _STATIC_FIX_COUNT:
            return "prompt_fix_leak", None

        return "verified", provisional
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def discover_juliet_candidates(juliet_dir: Path) -> tuple[dict[str, list[Path]], dict[str, dict[str, int]]]:
    """Scan `/scratch/juliet-raw/testcases` for all 9 target CWEs and order files for maximum diversity."""
    testcases_root = juliet_dir / "testcases"
    if not testcases_root.is_dir():
        raise FileNotFoundError(f"Juliet testcases directory not found: {testcases_root}")

    ordered_by_cwe: dict[str, list[Path]] = {}
    raw_counts: dict[str, dict[str, int]] = {}

    for cwe in ALL_TARGET_CWES:
        cwe_prefix = cwe.replace("-", "") + "_"
        matches = sorted(d for d in testcases_root.iterdir() if d.is_dir() and d.name.startswith(cwe_prefix))
        if len(matches) != 1:
            raise FileNotFoundError(f"Expected 1 CWE directory for {cwe}, found: {matches}")
        cwe_dir = matches[0]

        all_c: list[Path] = []
        single_c: list[Path] = []
        multi_c: list[Path] = []
        cpp_count = 0
        for root, _, files in os.walk(cwe_dir):
            for f in sorted(files):
                p = Path(root) / f
                if f.endswith(".c"):
                    all_c.append(p)
                    if re.search(r"_\d+\.c$", f):
                        single_c.append(p)
                    elif re.search(r"_\d+[a-z]\.c$", f):
                        multi_c.append(p)
                elif f.endswith(".cpp"):
                    cpp_count += 1

        raw_counts[cwe] = {
            "directory": cwe_dir.name,
            "total_c_files": len(all_c),
            "single_file_c": len(single_c),
            "multi_file_c": len(multi_c),
            "cpp_files": cpp_count,
        }

        # Group single-file .c by template_group, order within each template by FLOW_RANK,
        # and interleave round-robin across template_groups so prefix subsets span all templates & flow types.
        by_group: dict[str, list[Path]] = defaultdict(list)
        for p in single_c:
            tg = compute_template_group(p, cwe=cwe)
            by_group[tg].append(p)

        sorted_groups = sorted(by_group.keys())
        for g_idx, tg in enumerate(sorted_groups):
            ranked = sorted(
                by_group[tg],
                key=lambda p: (
                    FLOW_RANK.get(re.search(r"_(\d+)\.c$", p.name).group(1), 999),  # type: ignore[union-attr]
                    p.name,
                ),
            )
            if len(ranked) > 1:
                rot = g_idx % min(len(ranked), 10)
                ranked = ranked[rot:] + ranked[:rot]
            by_group[tg] = ranked

        interleaved: list[Path] = []
        max_len = max((len(v) for v in by_group.values()), default=0)
        for idx in range(max_len):
            for tg in sorted_groups:
                grp_list = by_group[tg]
                if idx < len(grp_list):
                    interleaved.append(grp_list[idx])

        ordered_by_cwe[cwe] = interleaved

    return ordered_by_cwe, raw_counts


def _stratified_cap_by_cwe(
    records: list[dict[str, Any]],
    target_total: int | None,
    seed: int,
) -> list[dict[str, Any]]:
    """Downsample `records` to `target_total` evenly across CWEs while preserving template diversity."""
    if target_total is None or len(records) <= target_total:
        return list(records)

    rng = random.Random(seed)
    by_cwe: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cwe[r["cwe"]].append(r)

    # Shuffle deterministically within each CWE, keeping round-robin across template_group
    ordered_buckets: dict[str, list[dict[str, Any]]] = {}
    for cwe, items in sorted(by_cwe.items()):
        by_tg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_tg[it["template_group"]].append(it)
        tgs = sorted(by_tg.keys())
        rng.shuffle(tgs)
        for tg in tgs:
            rng.shuffle(by_tg[tg])
        inter: list[dict[str, Any]] = []
        max_l = max(len(v) for v in by_tg.values())
        for i in range(max_l):
            for tg in tgs:
                if i < len(by_tg[tg]):
                    inter.append(by_tg[tg][i])
        ordered_buckets[cwe] = inter

    # Water-filling allocation across CWEs so smaller CWEs aren't starved
    cwes_remaining = sorted(ordered_buckets.keys())
    quotas: dict[str, int] = {c: 0 for c in cwes_remaining}
    budget = target_total
    while budget > 0 and cwes_remaining:
        share = max(1, budget // len(cwes_remaining))
        progressed = False
        for c in list(cwes_remaining):
            avail = len(ordered_buckets[c]) - quotas[c]
            if avail <= 0:
                cwes_remaining.remove(c)
                continue
            take = min(share, avail, budget)
            quotas[c] += take
            budget -= take
            progressed = True
            if quotas[c] >= len(ordered_buckets[c]):
                cwes_remaining.remove(c)
            if budget == 0:
                break
        if not progressed:
            break

    selected: list[dict[str, Any]] = []
    for c in sorted(ordered_buckets.keys()):
        selected.extend(ordered_buckets[c][: quotas[c]])
    return selected


def assign_splits(
    verified_by_cwe: dict[str, list[dict[str, Any]]],
    target_train: int | None,
    target_val_id: int | None,
    target_val_ood: int | None,
    seed: int,
) -> tuple[list[TaskRecord], list[TaskRecord], list[TaskRecord]]:
    """Assign zero-leakage `train`, `val_id`, and `val_ood` splits grouped strictly by `template_group`."""
    rng = random.Random(seed)

    # 1. val_ood: strictly TARGET_CWES_OOD (CWE-415, CWE-416)
    ood_raw: list[dict[str, Any]] = []
    for cwe in TARGET_CWES_OOD:
        ood_raw.extend(verified_by_cwe.get(cwe, []))
    ood_capped = _stratified_cap_by_cwe(ood_raw, target_total=target_val_ood, seed=seed + 101)

    # 2. train vs val_id across TARGET_CWES_TRAIN_ID, partitioned strictly at template_group level
    total_id_available = sum(len(verified_by_cwe.get(c, [])) for c in TARGET_CWES_TRAIN_ID)
    if target_val_id is not None:
        # Scale val_id target gracefully on small smoke runs so train always keeps majority of tasks
        effective_val_id = min(target_val_id, max(len(TARGET_CWES_TRAIN_ID), int(round(total_id_available * 0.25))))
    else:
        effective_val_id = max(len(TARGET_CWES_TRAIN_ID), int(round(total_id_available * 0.12)))

    per_cwe_val_target = max(1, math.ceil(effective_val_id / len(TARGET_CWES_TRAIN_ID)))

    train_raw: list[dict[str, Any]] = []
    val_id_raw: list[dict[str, Any]] = []

    for cwe in TARGET_CWES_TRAIN_ID:
        items = verified_by_cwe.get(cwe, [])
        if not items:
            continue
        by_tg: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for it in items:
            by_tg[it["template_group"]].append(it)

        tgs = sorted(by_tg.keys())
        rng.shuffle(tgs)

        if len(tgs) == 1:
            # Never overlap template_group; if only 1 group exists, keep in train
            train_raw.extend(by_tg[tgs[0]])
            continue

        # Reserve ~22% of template_groups per CWE for val_id (at least 2 when >=3 groups)
        # while always keeping majority of templates in train.
        max_val_tgs = max(1, len(tgs) - max(1, math.ceil(len(tgs) * 0.6)))
        desired_val_tgs = max(2 if len(tgs) >= 3 else 1, round(len(tgs) * 0.22))
        target_val_tgs = min(max_val_tgs, desired_val_tgs, len(tgs) - 1)
        val_tgs: list[str] = tgs[:target_val_tgs]

        val_tg_set = set(val_tgs)
        for tg in tgs:
            if tg in val_tg_set:
                val_id_raw.extend(by_tg[tg])
            else:
                train_raw.extend(by_tg[tg])

    val_id_capped = _stratified_cap_by_cwe(val_id_raw, target_total=target_val_id, seed=seed + 202)
    train_capped = _stratified_cap_by_cwe(train_raw, target_total=target_train, seed=seed + 303)

    # Deterministic shuffle of final splits and clean TaskRecord projection
    rng.shuffle(train_capped)
    rng.shuffle(val_id_capped)
    rng.shuffle(ood_capped)

    def _finalize(records: list[dict[str, Any]], split_name: SplitName) -> list[TaskRecord]:
        out: list[TaskRecord] = []
        for idx, rec in enumerate(records):
            out.append(
                TaskRecord(
                    task_id=f"{split_name}_{idx:05d}",
                    cwe=rec["cwe"],
                    template_group=rec["template_group"],
                    split=split_name,
                    buggy_code=rec["buggy_code"],
                    asan_report=rec["asan_report"],
                    test_harness=rec["test_harness"],
                    entry_signature=rec["entry_signature"],
                    expected_stdout=rec["expected_stdout"],
                    expected_exit_code=int(rec["expected_exit_code"]),
                    reference_patch_code=rec["reference_patch_code"],
                )
            )
        return out

    train_split = _finalize(train_capped, "train")
    val_id_split = _finalize(val_id_capped, "val_id")
    val_ood_split = _finalize(ood_capped, "val_ood")

    # Invariant assertions before saving
    train_groups = {r["template_group"] for r in train_split}
    val_id_groups = {r["template_group"] for r in val_id_split}
    val_ood_groups = {r["template_group"] for r in val_ood_split}
    assert not (train_groups & val_id_groups), f"Leak between train and val_id: {train_groups & val_id_groups}"
    assert not (train_groups & val_ood_groups), f"Leak between train and val_ood: {train_groups & val_ood_groups}"
    assert not (val_id_groups & val_ood_groups), f"Leak between val_id and val_ood: {val_id_groups & val_ood_groups}"

    ood_cwes = {r["cwe"] for r in val_ood_split}
    assert ood_cwes <= set(TARGET_CWES_OOD), f"Unexpected CWE in val_ood: {ood_cwes}"
    assert not ({r["cwe"] for r in train_split} & set(TARGET_CWES_OOD)), "OOD CWE leaked into train!"
    assert not ({r["cwe"] for r in val_id_split} & set(TARGET_CWES_OOD)), "OOD CWE leaked into val_id!"

    return train_split, val_id_split, val_ood_split


TASK_ARROW_SCHEMA = pa.schema(
    [
        ("task_id", pa.string()),
        ("cwe", pa.string()),
        ("template_group", pa.string()),
        ("split", pa.string()),
        ("buggy_code", pa.string()),
        ("asan_report", pa.string()),
        ("test_harness", pa.string()),
        ("entry_signature", pa.string()),
        ("expected_stdout", pa.string()),
        ("expected_exit_code", pa.int64()),
        ("reference_patch_code", pa.string()),
    ]
)


def write_split_files(records: list[TaskRecord], output_dir: Path, split_name: str) -> None:
    """Save `<split_name>.jsonl` and `<split_name>.parquet`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = output_dir / f"{split_name}.jsonl"
    parquet_path = output_dir / f"{split_name}.parquet"

    with jsonl_path.open("w", encoding="utf-8", newline="\n") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    table = pa.Table.from_pylist([dict(r) for r in records], schema=TASK_ARROW_SCHEMA)
    pq.write_table(table, parquet_path, compression="zstd")


def build_dataset(
    juliet_dir: Path,
    output_dir: Path,
    limit_per_cwe: int | None = None,
    target_train: int | None = None,
    target_val_id: int | None = 210,
    target_val_ood: int | None = None,
    workers: int = 24,
    seed: int = 42,
) -> dict[str, Any]:
    """Run parallel extraction, runtime sanitizer verification, splitting, and serialization."""
    t0 = time.monotonic()
    ordered_by_cwe, raw_counts = discover_juliet_candidates(juliet_dir)

    if SHM_BUILD_ROOT.exists():
        shutil.rmtree(SHM_BUILD_ROOT, ignore_errors=True)
    SHM_BUILD_ROOT.mkdir(parents=True, exist_ok=True)

    verified_by_cwe: dict[str, list[dict[str, Any]]] = {c: [] for c in ALL_TARGET_CWES}
    status_counts_by_cwe: dict[str, Counter[str]] = {c: Counter() for c in ALL_TARGET_CWES}
    flow_counts_by_cwe: dict[str, Counter[str]] = {c: Counter() for c in ALL_TARGET_CWES}
    good_kind_counts_by_cwe: dict[str, Counter[str]] = {c: Counter() for c in ALL_TARGET_CWES}

    try:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            if limit_per_cwe is None:
                # Full build: submit all candidate files across all 9 target CWEs
                fut_to_meta = {}
                for cwe in ALL_TARGET_CWES:
                    for path in ordered_by_cwe[cwe]:
                        fut = pool.submit(verify_single_file, str(path), cwe, str(SHM_BUILD_ROOT))
                        fut_to_meta[fut] = (cwe, path)

                total_submitted = len(fut_to_meta)
                done_count = 0
                for fut in list(fut_to_meta.keys()):
                    cwe, _ = fut_to_meta[fut]
                    status, rec = fut.result()
                    status_counts_by_cwe[cwe][status] += 1
                    if status == "verified" and rec is not None:
                        if "buf_a" in rec["buggy_code"] and "buf_b" in rec["buggy_code"]:
                            status_counts_by_cwe[cwe]["filtered_dual_buf_swap"] += 1
                        else:
                            verified_by_cwe[cwe].append(rec)
                            flow_counts_by_cwe[cwe][rec["_flow_variant"]] += 1
                            good_kind_counts_by_cwe[cwe][rec["_chosen_good"]] += 1
                    done_count += 1
                    if done_count % 500 == 0 or done_count == total_submitted:
                        tot_ver = sum(len(v) for v in verified_by_cwe.values())
                        print(
                            f"[build_dataset] processed {done_count}/{total_submitted} files "
                            f"({tot_ver} verified) in {time.monotonic() - t0:.1f}s",
                            flush=True,
                        )
            else:
                # Bounded smoke/sample build: feed candidates per CWE concurrently until each CWE hits limit_per_cwe
                next_idx: dict[str, int] = {c: 0 for c in ALL_TARGET_CWES}
                in_flight: dict[Any, str] = {}

                def _top_up() -> None:
                    for cwe in ALL_TARGET_CWES:
                        cwe_in_flight = sum(1 for c in in_flight.values() if c == cwe)
                        needed = limit_per_cwe - len(verified_by_cwe[cwe])
                        if needed <= 0:
                            continue
                        # Submit a small lookahead buffer so fast workers stay saturated
                        target_inflight = min(needed + 2, max(4, workers // 2))
                        while cwe_in_flight < target_inflight and next_idx[cwe] < len(ordered_by_cwe[cwe]):
                            p = ordered_by_cwe[cwe][next_idx[cwe]]
                            next_idx[cwe] += 1
                            fut = pool.submit(verify_single_file, str(p), cwe, str(SHM_BUILD_ROOT))
                            in_flight[fut] = cwe
                            cwe_in_flight += 1

                _top_up()
                while in_flight:
                    done, _ = wait(list(in_flight.keys()), return_when=FIRST_COMPLETED)
                    for fut in done:
                        cwe = in_flight.pop(fut)
                        status, rec = fut.result()
                        status_counts_by_cwe[cwe][status] += 1
                        if status == "verified" and rec is not None:
                            if "buf_a" in rec["buggy_code"] and "buf_b" in rec["buggy_code"]:
                                status_counts_by_cwe[cwe]["filtered_dual_buf_swap"] += 1
                            elif len(verified_by_cwe[cwe]) < limit_per_cwe:
                                verified_by_cwe[cwe].append(rec)
                                flow_counts_by_cwe[cwe][rec["_flow_variant"]] += 1
                                good_kind_counts_by_cwe[cwe][rec["_chosen_good"]] += 1
                    _top_up()
    finally:
        shutil.rmtree(SHM_BUILD_ROOT, ignore_errors=True)

    # Sort verified items deterministically before split assignment
    for cwe in ALL_TARGET_CWES:
        verified_by_cwe[cwe].sort(key=lambda r: (r["template_group"], r["_flow_variant"], r["_source_file"]))

    train_split, val_id_split, val_ood_split = assign_splits(
        verified_by_cwe=verified_by_cwe,
        target_train=target_train,
        target_val_id=target_val_id,
        target_val_ood=target_val_ood,
        seed=seed,
    )

    write_split_files(train_split, output_dir=output_dir, split_name="train")
    write_split_files(val_id_split, output_dir=output_dir, split_name="val_id")
    write_split_files(val_ood_split, output_dir=output_dir, split_name="val_ood")

    elapsed = round(time.monotonic() - t0, 2)

    def _split_summary(records: list[TaskRecord]) -> dict[str, Any]:
        cwe_counts = dict(sorted(Counter(r["cwe"] for r in records).items()))
        tgs = {r["template_group"] for r in records}
        return {
            "num_tasks": len(records),
            "num_template_groups": len(tgs),
            "cwe_counts": cwe_counts,
            "avg_buggy_chars": round(sum(len(r["buggy_code"]) for r in records) / max(1, len(records)), 1),
            "avg_asan_report_chars": round(sum(len(r["asan_report"]) for r in records) / max(1, len(records)), 1),
        }

    stats: dict[str, Any] = {
        "juliet_dir": str(juliet_dir),
        "output_dir": str(output_dir),
        "seed": seed,
        "limit_per_cwe": limit_per_cwe,
        "target_train": target_train,
        "target_val_id": target_val_id,
        "target_val_ood": target_val_ood,
        "elapsed_seconds": elapsed,
        "raw_juliet_counts": raw_counts,
        "verified_per_cwe": {c: len(verified_by_cwe[c]) for c in ALL_TARGET_CWES},
        "verified_templates_per_cwe": {
            c: len({r["template_group"] for r in verified_by_cwe[c]}) for c in ALL_TARGET_CWES
        },
        "status_breakdown_per_cwe": {c: dict(status_counts_by_cwe[c]) for c in ALL_TARGET_CWES},
        "chosen_good_variant_counts": {c: dict(good_kind_counts_by_cwe[c]) for c in ALL_TARGET_CWES},
        "flow_variant_counts": {c: dict(flow_counts_by_cwe[c]) for c in ALL_TARGET_CWES},
        "splits": {
            "train": _split_summary(train_split),
            "val_id": _split_summary(val_id_split),
            "val_ood": _split_summary(val_ood_split),
        },
        "zero_template_group_overlap": True,
    }

    stats_path = output_dir / "dataset_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"[build_dataset] DONE in {elapsed:.2f}s -> "
        f"train={len(train_split)}, val_id={len(val_id_split)}, val_ood={len(val_ood_split)} "
        f"(saved to {output_dir})",
        flush=True,
    )
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build verifiable Juliet C ASan/UBSan RLVR dataset.")
    parser.add_argument("--juliet-dir", type=Path, default=Path("/scratch/juliet-raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("/scratch/c-asan-rlvr/data"))
    parser.add_argument("--limit-per-cwe", type=int, default=None)
    parser.add_argument("--target-train", type=int, default=None)
    parser.add_argument("--target-val-id", type=int, default=210)
    parser.add_argument("--target-val-ood", type=int, default=None)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    build_dataset(
        juliet_dir=args.juliet_dir,
        output_dir=args.output_dir,
        limit_per_cwe=args.limit_per_cwe,
        target_train=args.target_train,
        target_val_id=args.target_val_id,
        target_val_ood=args.target_val_ood,
        workers=args.workers,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
