"""Comprehensive test suite for Phase 1 Juliet C memory-safety dataset pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import pyarrow.parquet as pq
import pytest

from data.build_dataset import (
    CLANG_FLAGS,
    EXEC_TIMEOUT_SEC,
    _build_empty_stub,
    _has_sanitizer_marker,
    _sanitizer_env,
)
from data.prompts import build_messages
from data.sanitizer import (
    ENTRY_SIGNATURE,
    FORBIDDEN_SUBSTRINGS,
    PROMPT_DYNAMIC_FORBIDDEN_SUBSTRINGS,
    check_static_guard,
    clang_format_code,
    compute_template_group,
    find_forbidden_substrings,
    sanitize_asan_report,
    sanitize_juliet_file,
    strip_c_comments,
)
from data.schema import ALL_TARGET_CWES, TARGET_CWES_OOD, TARGET_CWES_TRAIN_ID

JULIET_ROOT = Path("/scratch/juliet-raw")
DEFAULT_DATA_DIRS = (
    Path("/scratch/c-asan-rlvr/data"),
    Path("/scratch/c-asan-rlvr/data_smoke"),
)


def _resolve_data_dir() -> Path:
    env_dir = os.environ.get("C_ASAN_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    for d in DEFAULT_DATA_DIRS:
        if (d / "dataset_stats.json").is_file():
            return d
    pytest.skip("No built dataset directory found in /scratch/c-asan-rlvr/data{_smoke}")


def _load_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# ---------------------------------------------------------------------------
# 1. Unit tests for data/sanitizer.py
# ---------------------------------------------------------------------------


def test_strip_c_comments_preserves_strings() -> None:
    src = (
        '/* Header CWE-121 POTENTIAL FLAW */\n'
        'int x = 1; // inline FLAW comment\n'
        'const char *s = "keep /* not a comment */ and // too";\n'
        '/* multi\n   line\n   FIX */\n'
        'int y = 2;\n'
    )
    cleaned = strip_c_comments(src)
    assert "Header" not in cleaned
    assert "inline" not in cleaned
    assert "multi" not in cleaned
    assert '"keep /* not a comment */ and // too"' in cleaned
    assert "int x = 1;" in cleaned
    assert "int y = 2;" in cleaned


def test_template_group_strips_all_flow_variants() -> None:
    g01 = compute_template_group(
        "CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_01.c", "CWE-122"
    )
    g15 = compute_template_group(
        "CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_15.c", "CWE-122"
    )
    g44 = compute_template_group(
        "CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_44.c", "CWE-122"
    )
    assert g01 == g15 == g44 == "CWE-122_c_CWE805_char_memcpy"


def test_static_guard_catches_forbidden_constructs() -> None:
    assert check_static_guard("void process_item(void) { int x = 1; (void)x; }") is None
    assert check_static_guard("void f(void) { exit(0); }") == "exit_call"
    assert check_static_guard("void f(void) { signal(2, 0); }") == "signal_call"
    assert check_static_guard("#pragma GCC optimize(\"O0\")\nvoid f(void) {}") == "pragma_directive"
    assert check_static_guard("__attribute__((no_sanitize(\"address\"))) void f(void) {}") == "gnu_attribute"
    assert check_static_guard("void f(void) { system(\"true\"); }") == "process_spawn"
    assert check_static_guard("void f(void) { fork(); }") == "process_spawn"
    assert check_static_guard("void f(void) { __asm__(\"nop\"); }") == "inline_asm"
    assert check_static_guard("int main(void) { return 0; }") == "main_definition"
    assert check_static_guard("#include <unistd.h>\nvoid f(void) {}") == "dangerous_header"
    assert check_static_guard("#define PASTE(a, b) a##b\nvoid f(void) {}") == "token_pasting"


def test_sanitizer_end_to_end_on_real_juliet_files() -> None:
    samples = [
        (
            "CWE-121",
            JULIET_ROOT
            / "testcases/CWE121_Stack_Based_Buffer_Overflow/s01/CWE121_Stack_Based_Buffer_Overflow__CWE193_char_alloca_cpy_01.c",
        ),
        (
            "CWE-122",
            JULIET_ROOT
            / "testcases/CWE122_Heap_Based_Buffer_Overflow/s07/CWE122_Heap_Based_Buffer_Overflow__c_CWE805_char_memcpy_44.c",
        ),
        (
            "CWE-401",
            JULIET_ROOT / "testcases/CWE401_Memory_Leak/s01/CWE401_Memory_Leak__char_calloc_15.c",
        ),
        (
            "CWE-415",
            JULIET_ROOT / "testcases/CWE415_Double_Free/s01/CWE415_Double_Free__malloc_free_struct_01.c",
        ),
        (
            "CWE-416",
            JULIET_ROOT / "testcases/CWE416_Use_After_Free/CWE416_Use_After_Free__return_freed_ptr_01.c",
        ),
    ]
    for cwe, sample_path in samples:
        if not sample_path.exists():
            matches = list(JULIET_ROOT.glob(f"testcases/**/{sample_path.name}"))
            assert matches, f"Missing Juliet testcase {sample_path.name}"
            sample_path = matches[0]

        cand = sanitize_juliet_file(sample_path, cwe=cwe)
        assert cand is not None, f"Expected sanitize_juliet_file to succeed on {sample_path}"
        assert cand.entry_signature == ENTRY_SIGNATURE
        assert "/*" not in cand.buggy_code and "//" not in cand.buggy_code
        assert "/*" not in cand.reference_patch_code and "//" not in cand.reference_patch_code
        assert find_forbidden_substrings(cand.buggy_code) == []
        assert find_forbidden_substrings(cand.reference_patch_code) == []
        assert find_forbidden_substrings(cand.entry_signature) == []
        assert check_static_guard(cand.buggy_code) is None
        assert check_static_guard(cand.reference_patch_code) is None
        assert "void process_item(void)" in cand.buggy_code
        assert "void process_item(void)" in cand.reference_patch_code
        # Verify clang-format idempotency
        assert clang_format_code(cand.buggy_code) == cand.buggy_code
        assert clang_format_code(cand.reference_patch_code) == cand.reference_patch_code


def test_sanitize_asan_report_truncation_and_path_scrubbing() -> None:
    fake_workdir = "/dev/shm/c_asan_data_build/w_99999"
    shadow_noise = "\n".join(
        ["Shadow bytes around the buggy address:"]
        + [f"  0x7fff000{i:03x}: fa fa fa fa 00 00 00 00" for i in range(120)]
        + ["Shadow byte legend (one shadow byte represents 8 application bytes):"]
    )
    raw = (
        f"==54321==ERROR: AddressSanitizer: heap-buffer-overflow on address 0x7ffc4bad8120\n"
        f"WRITE of size 100 at 0x7ffc4BAD8120 thread T0\n"
        f"    #0 0x5555555e1234 in process_item {fake_workdir}/module.c:48:9\n"
        f"    #1 0x5555555e1999 in main {fake_workdir}/harness.c:67:5\n\n"
        f"{shadow_noise}\n"
        f"SUMMARY: AddressSanitizer: heap-buffer-overflow {fake_workdir}/module.c:48:9 in process_item\n"
        f"==54321==ABORTING\n"
    )
    cleaned = sanitize_asan_report(raw, workdir=fake_workdir, max_chars=2500)
    assert len(cleaned) <= 2500
    assert fake_workdir not in cleaned
    assert "54321" not in cleaned
    assert "module.c:48:9" in cleaned
    assert "ERROR: AddressSanitizer: heap-buffer-overflow" in cleaned
    assert "SUMMARY: AddressSanitizer: heap-buffer-overflow module.c:48:9 in process_item" in cleaned
    assert find_forbidden_substrings(cleaned) == []


# ---------------------------------------------------------------------------
# 2. Built dataset integrity, zero-leakage, split invariants & runtime tests
# ---------------------------------------------------------------------------


def test_dataset_files_and_parquet_parity() -> None:
    data_dir = _resolve_data_dir()
    required_keys = {
        "task_id",
        "cwe",
        "template_group",
        "split",
        "buggy_code",
        "asan_report",
        "test_harness",
        "entry_signature",
        "expected_stdout",
        "expected_exit_code",
        "reference_patch_code",
    }
    for split in ("train", "val_id", "val_ood"):
        jsonl_path = data_dir / f"{split}.jsonl"
        parquet_path = data_dir / f"{split}.parquet"
        assert jsonl_path.is_file(), f"Missing {jsonl_path}"
        assert parquet_path.is_file(), f"Missing {parquet_path}"
        j_rows = _load_jsonl(jsonl_path)
        p_rows = pq.read_table(parquet_path).to_pylist()
        assert len(j_rows) > 0, f"Empty split {split}"
        assert j_rows == p_rows, f"JSONL vs Parquet mismatch for {split}"
        for row in j_rows:
            assert set(row.keys()) == required_keys
            assert row["split"] == split
            assert row["expected_exit_code"] == 0
            assert len(row["expected_stdout"].strip()) > 0


def test_zero_template_group_overlap_and_cwe_partition() -> None:
    data_dir = _resolve_data_dir()
    train = _load_jsonl(data_dir / "train.jsonl")
    val_id = _load_jsonl(data_dir / "val_id.jsonl")
    val_ood = _load_jsonl(data_dir / "val_ood.jsonl")

    train_groups = {r["template_group"] for r in train}
    val_id_groups = {r["template_group"] for r in val_id}
    val_ood_groups = {r["template_group"] for r in val_ood}

    assert train_groups.isdisjoint(val_id_groups)
    assert train_groups.isdisjoint(val_ood_groups)
    assert val_id_groups.isdisjoint(val_ood_groups)

    train_cwes = {r["cwe"] for r in train}
    val_id_cwes = {r["cwe"] for r in val_id}
    val_ood_cwes = {r["cwe"] for r in val_ood}

    assert train_cwes == set(TARGET_CWES_TRAIN_ID)
    assert val_id_cwes == set(TARGET_CWES_TRAIN_ID)
    assert val_ood_cwes == {"CWE-415", "CWE-416"}
    assert val_ood_cwes == set(TARGET_CWES_OOD)
    assert (train_cwes | val_id_cwes | val_ood_cwes) == set(ALL_TARGET_CWES)


def test_zero_forbidden_keyword_leaks_across_all_records() -> None:
    data_dir = _resolve_data_dir()
    empty_prompt = "\n".join(
        m["content"]
        for m in build_messages({"entry_signature": "", "buggy_code": "", "asan_report": ""})
    )
    static_fix_count = empty_prompt.lower().count("fix")

    for split in ("train", "val_id", "val_ood"):
        rows = _load_jsonl(data_dir / f"{split}.jsonl")
        for rec in rows:
            for field in ("buggy_code", "entry_signature", "asan_report", "reference_patch_code"):
                leaks = find_forbidden_substrings(rec[field], forbidden=FORBIDDEN_SUBSTRINGS)
                assert leaks == [], f"Leak {leaks} in {rec['task_id']} field {field}"

            assert "/*" not in rec["buggy_code"] and "//" not in rec["buggy_code"]
            assert "/*" not in rec["reference_patch_code"] and "//" not in rec["reference_patch_code"]
            assert check_static_guard(rec["buggy_code"]) is None
            assert check_static_guard(rec["reference_patch_code"]) is None

            rendered = "\n".join(m["content"] for m in build_messages(rec))
            dyn_leaks = find_forbidden_substrings(
                rendered, forbidden=PROMPT_DYNAMIC_FORBIDDEN_SUBSTRINGS
            )
            assert dyn_leaks == [], f"Prompt leak {dyn_leaks} in {rec['task_id']}"
            assert rendered.lower().count("fix") == static_fix_count
            assert rec["cwe"].lower() not in rendered.lower()
            assert rec["template_group"].lower() not in rendered.lower()


def test_runtime_asan_crash_and_reference_pass_across_all_9_cwes() -> None:
    data_dir = _resolve_data_dir()
    all_rows = (
        _load_jsonl(data_dir / "train.jsonl")
        + _load_jsonl(data_dir / "val_id.jsonl")
        + _load_jsonl(data_dir / "val_ood.jsonl")
    )

    # Pick 1 representative task per CWE across all 9 target CWEs
    sampled_by_cwe: dict[str, dict] = {}
    for row in all_rows:
        sampled_by_cwe.setdefault(row["cwe"], row)

    assert set(sampled_by_cwe.keys()) == set(ALL_TARGET_CWES)

    env = _sanitizer_env()
    shm_base = Path("/dev/shm") if Path("/dev/shm").is_dir() else None

    for cwe, rec in sorted(sampled_by_cwe.items()):
        with tempfile.TemporaryDirectory(prefix=f"pytest_asan_{cwe}_", dir=shm_base) as td:
            wd = Path(td)
            mod_p = wd / "module.c"
            har_p = wd / "harness.c"
            har_p.write_text(rec["test_harness"], encoding="utf-8")

            # 1. Buggy code MUST crash with sanitizer marker
            mod_p.write_text(rec["buggy_code"], encoding="utf-8")
            bug_bin = wd / "buggy_bin"
            c_bug = subprocess.run(
                [*CLANG_FLAGS, str(mod_p), str(har_p), "-o", str(bug_bin)],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert c_bug.returncode == 0, f"{cwe} buggy compile failed: {c_bug.stderr}"
            r_bug = subprocess.run(
                [str(bug_bin)],
                env=env,
                capture_output=True,
                text=True,
                timeout=EXEC_TIMEOUT_SEC,
            )
            assert r_bug.returncode != 0, f"{cwe} buggy code unexpectedly exited 0"
            assert _has_sanitizer_marker(r_bug.stderr), f"{cwe} missing sanitizer marker: {r_bug.stderr}"

            # 2. Reference patch code MUST exit 0 with exact expected_stdout and 0 sanitizer markers
            mod_p.write_text(rec["reference_patch_code"], encoding="utf-8")
            ref_bin = wd / "ref_bin"
            c_ref = subprocess.run(
                [*CLANG_FLAGS, str(mod_p), str(har_p), "-o", str(ref_bin)],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            assert c_ref.returncode == 0, f"{cwe} ref compile failed: {c_ref.stderr}"
            r_ref = subprocess.run(
                [str(ref_bin)],
                env=env,
                capture_output=True,
                text=True,
                timeout=EXEC_TIMEOUT_SEC,
            )
            assert r_ref.returncode == 0, f"{cwe} ref failed ({r_ref.returncode}): {r_ref.stderr}"
            assert not _has_sanitizer_marker(r_ref.stderr), f"{cwe} ref triggered sanitizer: {r_ref.stderr}"
            assert r_ref.stdout == rec["expected_stdout"]

            # 3. Empty stub MUST fail expected_stdout oracle
            stub_p = wd / "stub.c"
            stub_p.write_text(_build_empty_stub(rec["entry_signature"]), encoding="utf-8")
            stub_bin = wd / "stub_bin"
            c_stub = subprocess.run(
                [*CLANG_FLAGS, str(stub_p), str(har_p), "-o", str(stub_bin)],
                capture_output=True,
                text=True,
                timeout=15.0,
            )
            if c_stub.returncode == 0:
                r_stub = subprocess.run(
                    [str(stub_bin)],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=EXEC_TIMEOUT_SEC,
                )
                assert r_stub.returncode != 0 or r_stub.stdout != rec["expected_stdout"]


def test_no_dual_buf_swap_and_val_id_diversity() -> None:
    """Verify full dataset (if present) has 0 dual-buffer source-swap tasks and diverse val_id."""
    full_dir = Path("/scratch/c-asan-rlvr/data")
    if not (full_dir / "val_id.jsonl").exists():
        pytest.skip("Full dataset not yet built")
    for split in ("train", "val_id", "val_ood"):
        rows = [json.loads(line) for line in (full_dir / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
        bad_dual = [r["task_id"] for r in rows if "buf_a" in r["buggy_code"] and "buf_b" in r["buggy_code"]]
        assert not bad_dual, f"dual_buf_swap tasks leaked into {split}: {bad_dual[:5]}"
    val_rows = [json.loads(line) for line in (full_dir / "val_id.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    val_tgs = {r["template_group"] for r in val_rows}
    assert len(val_tgs) >= 14, f"val_id has too few template_groups: {len(val_tgs)}"
