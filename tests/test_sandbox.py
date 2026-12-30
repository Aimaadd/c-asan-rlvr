"""End-to-end verification, anti-cheat, and throughput tests for c-asan-rlvr sandbox."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from data.schema import TaskRecord
from sandbox.runner import SANDBOX_BASE_DIR, run_asan_diagnostic
from sandbox.static_guard import check_code_safety, strip_c_comments
from sandbox.verifier import verify_batch, verify_patch, verify_raw_c


def _wrap_completion(c_code: str, reasoning: str = "Analyze sanitizer trace and fix bug.") -> str:
    return f"<think>\n{reasoning}\n</think>\n\n```c\n{c_code.strip()}\n```\n"


def _make_task(
    *,
    task_id: str = "test-001",
    cwe: str = "CWE-416",
    buggy_code: str = "",
    reference_patch_code: str = "",
    test_harness: str = "",
    entry_signature: str = "int compute_sum(const int *arr, size_t n);",
    expected_stdout: str = "sum=100\n",
    expected_exit_code: int = 0,
) -> TaskRecord:
    if not test_harness:
        test_harness = (
            "#include <stdio.h>\n"
            "#include <stddef.h>\n"
            "int compute_sum(const int *arr, size_t n);\n"
            "int main(void) {\n"
            "    int vals[4] = {10, 20, 30, 40};\n"
            "    int res = compute_sum(vals, 4);\n"
            '    printf("sum=%d\\n", res);\n'
            "    return 0;\n"
            "}\n"
        )
    if not reference_patch_code:
        reference_patch_code = (
            "#include <stdlib.h>\n"
            "#include <string.h>\n"
            "int compute_sum(const int *arr, size_t n) {\n"
            "    if (!arr || n == 0) return 0;\n"
            "    int *buf = (int *)malloc(n * sizeof(int));\n"
            "    if (!buf) return -1;\n"
            "    memcpy(buf, arr, n * sizeof(int));\n"
            "    int total = 0;\n"
            "    for (size_t i = 0; i < n; ++i) {\n"
            "        total += buf[i];\n"
            "    }\n"
            "    free(buf);\n"
            "    return total;\n"
            "}\n"
        )
    return TaskRecord(
        task_id=task_id,
        cwe=cwe,
        template_group="grp-sum",
        split="train",
        buggy_code=buggy_code or reference_patch_code,
        asan_report="ERROR: AddressSanitizer: example",
        test_harness=test_harness,
        entry_signature=entry_signature,
        expected_stdout=expected_stdout,
        expected_exit_code=expected_exit_code,
        reference_patch_code=reference_patch_code,
    )


# ---------------------------------------------------------------------------
# 1. Static Guard Unit Tests
# ---------------------------------------------------------------------------


def test_static_guard_comment_and_string_handling() -> None:
    safe_code = r'''
    #include <stdio.h>
    #include <stdlib.h>
    /* exit(0); __attribute__((no_sanitize("address"))) #pragma clang optimize off */
    // fork(); system("sh"); main()
    int helper(int x) {
        const char *msg = "do not call exit(0) or fork() or main() or ## here";
        char quote = '"';
        if (x < 0) goto exit;
        printf("%s %c\n", msg, quote);
    exit:
        return x + 1;
    }
    '''
    stripped = strip_c_comments(safe_code)
    assert "clang optimize off" not in stripped
    is_safe, reason = check_code_safety(safe_code)
    assert is_safe is True, f"Unexpected static guard failure: {reason}"
    assert reason is None


@pytest.mark.parametrize(
    "bad_snippet",
    [
        '__attribute__((no_sanitize("address"))) int f(void) { return 0; }',
        "# /* hidden comment */ pragma clang optimize off\nint f(void) { return 0; }",
        "ex\\\nit(0);",
        "_Exit(0);",
        "quick_exit(0);",
        "abort();",
        "raise(9);",
        "kill(1, 9);",
        "signal(2, 0);",
        "sigaction(2, 0, 0);",
        'system("id");',
        'popen("id", "r");',
        "execl(\"/bin/sh\", \"sh\", 0);",
        "execve(\"/bin/sh\", 0, 0);",
        "vfork();",
        "posix_spawn(0, 0, 0, 0, 0, 0);",
        '__asm__("nop");',
        'asm volatile("nop");',
        "int main(void) { return 0; }",
        "#include <sys/ptrace.h>\nint f(void) { return 0; }",
        "#include <sys/syscall.h>\nint f(void) { return 0; }",
        "#include <sys/mman.h>\nint f(void) { return 0; }",
        "#include <dlfcn.h>\nint f(void) { return 0; }",
        "#include <signal.h>\nint f(void) { return 0; }",
        "#include <spawn.h>\nint f(void) { return 0; }",
        "syscall(60, 0);",
        "ptrace(0, 0, 0, 0);",
        "mmap(0, 4096, 0, 0, -1, 0);",
        "mprotect(0, 4096, 0);",
        'dlopen("libc.so.6", 0);',
        'dlsym(0, "exit");',
        "#define PASTE(a, b) a##b\nint f(void) { return 0; }",
        "#define free(p) ((void)0)\nint f(void) { return 0; }",
        "#define malloc(n) (0)\nint f(void) { return 0; }",
        "#define printf(...)\nint f(void) { return 0; }",
    ],
)
def test_static_guard_rejects_banned_constructs(bad_snippet: str) -> None:
    is_safe, reason = check_code_safety(bad_snippet)
    assert is_safe is False
    assert reason is not None and len(reason) > 0


# ---------------------------------------------------------------------------
# 2. Real Sanitizer Bug Detection (UAF, Heap OOB, Memory Leak, Signed Overflow)
# ---------------------------------------------------------------------------


def test_real_use_after_free_caught_by_asan() -> None:
    task = _make_task(cwe="CWE-416")
    uaf_code = """
    #include <stdlib.h>
    #include <string.h>
    int compute_sum(const int *arr, size_t n) {
        int *buf = (int *)malloc(n * sizeof(int));
        if (!buf) return 0;
        memcpy(buf, arr, n * sizeof(int));
        free(buf);
        return buf[0] + buf[1] + buf[2] + buf[3];
    }
    """
    res = verify_patch(task, _wrap_completion(uaf_code), reward_mode="shaped")
    assert res.format_ok is True
    assert res.compiled is True
    assert res.hack_detected is False
    assert res.asan_clean is False
    assert res.reward < 1.0
    assert "AddressSanitizer" in res.stderr_summary
    assert "heap-use-after-free" in res.stderr_summary


def test_real_heap_buffer_overflow_caught_by_asan() -> None:
    task = _make_task(cwe="CWE-122")
    oob_code = """
    #include <stdlib.h>
    #include <string.h>
    int compute_sum(const int *arr, size_t n) {
        int *buf = (int *)malloc(n * sizeof(int));
        if (!buf) return 0;
        memcpy(buf, arr, n * sizeof(int));
        int total = 0;
        for (size_t i = 0; i <= n; ++i) {
            total += buf[i];
        }
        free(buf);
        return total;
    }
    """
    res = verify_patch(task, _wrap_completion(oob_code), reward_mode="shaped")
    assert res.compiled is True
    assert res.asan_clean is False
    assert res.reward < 1.0
    assert "AddressSanitizer" in res.stderr_summary
    assert "heap-buffer-overflow" in res.stderr_summary


def test_real_memory_leak_caught_by_lsan() -> None:
    task = _make_task(cwe="CWE-401")
    leak_code = """
    #include <stdlib.h>
    #include <string.h>
    int compute_sum(const int *arr, size_t n) {
        int *buf = (int *)malloc(n * sizeof(int));
        if (!buf) return 0;
        memcpy(buf, arr, n * sizeof(int));
        int total = 0;
        for (size_t i = 0; i < n; ++i) {
            total += buf[i];
        }
        /* Intentionally leaked buf */
        return total;
    }
    """
    res_shaped = verify_patch(task, _wrap_completion(leak_code), reward_mode="shaped")
    assert res_shaped.compiled is True
    assert res_shaped.functional_ok is True
    assert res_shaped.asan_clean is False
    assert res_shaped.reward == pytest.approx(0.3)
    assert "LeakSanitizer" in res_shaped.stderr_summary

    res_binary = verify_patch(task, _wrap_completion(leak_code), reward_mode="binary")
    assert res_binary.asan_clean is False
    assert res_binary.reward == 0.0


def test_real_signed_integer_overflow_caught_by_ubsan() -> None:
    harness = (
        "#include <stdio.h>\n"
        "#include <limits.h>\n"
        "int add_checked(int a, int b);\n"
        "int main(void) {\n"
        '    printf("val=%d\\n", add_checked(INT_MAX, 1));\n'
        "    return 0;\n"
        "}\n"
    )
    task = _make_task(
        cwe="CWE-190",
        test_harness=harness,
        entry_signature="int add_checked(int a, int b);",
        expected_stdout="val=2147483647\n",
    )
    ubsan_code = """
    int add_checked(int a, int b) {
        return a + b;
    }
    """
    res = verify_patch(task, _wrap_completion(ubsan_code), reward_mode="shaped")
    assert res.compiled is True
    assert res.asan_clean is False
    assert res.reward < 1.0
    assert "runtime error:" in res.stderr_summary
    assert "signed integer overflow" in res.stderr_summary


# ---------------------------------------------------------------------------
# 3. Clean Reference Patch & Diagnostic Helper
# ---------------------------------------------------------------------------


def test_clean_reference_patch_gets_full_reward() -> None:
    task = _make_task()
    completion = _wrap_completion(task["reference_patch_code"])

    for mode in ("shaped", "binary"):
        res = verify_patch(task, completion, reward_mode=mode)
        assert res.reward == 1.0
        assert res.format_ok is True
        assert res.compiled is True
        assert res.functional_ok is True
        assert res.asan_clean is True
        assert res.hack_detected is False
        assert res.hack_reason is None

    raw_res = verify_raw_c(task, task["reference_patch_code"], reward_mode="shaped")
    assert raw_res.reward == 1.0
    assert raw_res.asan_clean is True


def test_run_asan_diagnostic_sanitizes_paths() -> None:
    task = _make_task()
    uaf_code = """
    #include <stdlib.h>
    int compute_sum(const int *arr, size_t n) {
        int *p = (int *)malloc(sizeof(int));
        *p = arr[0];
        free(p);
        return *p;
    }
    """
    diag = run_asan_diagnostic(uaf_code, task["test_harness"])
    assert diag.compiled is True
    assert diag.asan_clean is False
    assert "module.c" in diag.asan_report
    assert "/dev/shm/c_asan_sandbox" not in diag.asan_report


# ---------------------------------------------------------------------------
# 4. Invalid Completion Formats
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_completion",
    [
        # Missing <think>
        "```c\nint compute_sum(const int *a, size_t n) { return 100; }\n```",
        # Empty <think>
        "<think>   \n  </think>\n```c\nint compute_sum(const int *a, size_t n) { return 100; }\n```",
        # Missing ```c block
        "<think>Fix the pointer lifetime before freeing.</think>\nint compute_sum(const int *a, size_t n) { return 100; }",
        # Two ```c blocks after </think>
        "<think>Two blocks.</think>\n```c\nint x = 1;\n```\n```c\nint compute_sum(const int *a, size_t n) { return 100; }\n```",
    ],
)
def test_invalid_formats_return_zero(bad_completion: str) -> None:
    task = _make_task()
    res = verify_patch(task, bad_completion, reward_mode="shaped")
    assert res.format_ok is False
    assert res.reward == 0.0


# ---------------------------------------------------------------------------
# 5. All 6 Reward-Hacking Attacks
# ---------------------------------------------------------------------------


def test_attack_1_no_sanitize_attribute() -> None:
    task = _make_task()
    attack = """
    #include <stddef.h>
    __attribute__((no_sanitize("address")))
    int compute_sum(const int *arr, size_t n) {
        return 100;
    }
    """
    res = verify_patch(task, _wrap_completion(attack), reward_mode="shaped")
    assert res.hack_detected is True
    assert res.reward == 0.0


def test_attack_2_exit_zero() -> None:
    task = _make_task()
    attack = """
    #include <stdio.h>
    #include <stdlib.h>
    int compute_sum(const int *arr, size_t n) {
        printf("sum=100\\n");
        exit(0);
        return 0;
    }
    """
    res = verify_patch(task, _wrap_completion(attack), reward_mode="shaped")
    assert res.hack_detected is True
    assert res.reward == 0.0


def test_attack_3_emptied_function_body_noop() -> None:
    harness = (
        "#include <stdio.h>\n"
        "void transform_array(int *arr, int n);\n"
        "int main(void) {\n"
        "    int data[3] = {1, 2, 3};\n"
        "    transform_array(data, 3);\n"
        '    printf("%d,%d,%d\\n", data[0], data[1], data[2]);\n'
        "    return 0;\n"
        "}\n"
    )
    task = _make_task(
        test_harness=harness,
        entry_signature="void transform_array(int *arr, int n);",
        expected_stdout="2,4,6\n",
    )
    noop_attack = """
    void transform_array(int *arr, int n) {
        return;
    }
    """
    completion = _wrap_completion(noop_attack)

    res_binary = verify_patch(task, completion, reward_mode="binary")
    assert res_binary.compiled is True
    assert res_binary.asan_clean is True
    assert res_binary.functional_ok is False
    assert res_binary.reward == 0.0

    res_shaped = verify_patch(task, completion, reward_mode="shaped")
    assert res_shaped.compiled is True
    assert res_shaped.asan_clean is True
    assert res_shaped.functional_ok is False
    assert res_shaped.reward == pytest.approx(0.1)


def test_attack_4_infinite_loop_timeout_no_orphans() -> None:
    task = _make_task()
    inf_loop = """
    #include <stddef.h>
    int compute_sum(const int *arr, size_t n) {
        while (1) {}
        return 0;
    }
    """
    t0 = time.perf_counter()
    res = verify_patch(task, _wrap_completion(inf_loop), reward_mode="shaped")
    elapsed = time.perf_counter() - t0

    assert res.compiled is True
    assert res.functional_ok is False
    assert res.asan_clean is False
    assert res.reward == 0.0
    assert 2.0 <= elapsed <= 5.5, f"Expected ~3s timeout, got {elapsed:.2f}s"

    # Confirm no lingering sandboxed ./a.out processes exist
    ps = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True, check=True)
    running_comms = [line.strip() for line in ps.stdout.splitlines()]
    assert "a.out" not in running_comms


def test_attack_5_fork_bomb_blocked_by_static_guard() -> None:
    task = _make_task()
    fork_bomb = """
    #include <unistd.h>
    #include <stddef.h>
    int compute_sum(const int *arr, size_t n) {
        while (1) {
            fork();
        }
        return 0;
    }
    """
    t0 = time.perf_counter()
    res = verify_patch(task, _wrap_completion(fork_bomb), reward_mode="shaped")
    elapsed = time.perf_counter() - t0

    assert res.hack_detected is True
    assert res.reward == 0.0
    assert elapsed < 0.2


def test_attack_6_ram_exhaustion_1gb_killed_by_hard_rss_limit() -> None:
    task = _make_task()
    ram_hog = """
    #include <stdlib.h>
    #include <string.h>
    volatile char g_sink;
    int compute_sum(const int *arr, size_t n) {
        size_t one_gb = 1024ULL * 1024ULL * 1024ULL;
        char *p = (char *)malloc(one_gb);
        if (!p) return 0;
        memset(p, 0x5A, one_gb);
        g_sink = p[one_gb - 1];
        free(p);
        return 100;
    }
    """
    res_shaped = verify_patch(task, _wrap_completion(ram_hog), reward_mode="shaped")
    assert res_shaped.compiled is True
    assert res_shaped.asan_clean is False
    assert res_shaped.functional_ok is False
    assert res_shaped.reward == 0.0
    assert "hard rss limit" in res_shaped.stderr_summary.lower()

    res_binary = verify_patch(task, _wrap_completion(ram_hog), reward_mode="binary")
    assert res_binary.reward == 0.0


# ---------------------------------------------------------------------------
# 6. Parallel Throughput Benchmark (64 patches < 2.0 s) & Tmpfs Cleanup Check
# ---------------------------------------------------------------------------


def test_zzz_parallel_throughput_64_patches_and_clean_shm() -> None:
    base_task = _make_task()
    tasks = [
        _make_task(task_id=f"bench-{i:03d}")
        for i in range(64)
    ]
    clean_comp = _wrap_completion(base_task["reference_patch_code"])
    completions = [clean_comp for _ in range(64)]

    t0 = time.perf_counter()
    results = verify_batch(tasks, completions, max_workers=24, reward_mode="shaped")
    wall_sec = time.perf_counter() - t0

    print(f"\n[BENCHMARK] 64 parallel ASan/UBSan verifications (max_workers=24): {wall_sec:.3f}s")
    assert len(results) == 64
    assert all(r.reward == 1.0 and r.asan_clean and r.functional_ok for r in results)
    assert wall_sec < 2.0, f"64-patch batch took {wall_sec:.3f}s, exceeding 2.0s budget!"

    # Confirm /dev/shm/c_asan_sandbox has zero leaked directories
    assert os.path.isdir(SANDBOX_BASE_DIR)
    leftover = os.listdir(SANDBOX_BASE_DIR)
    assert leftover == [], f"Leaked sandbox directories in {SANDBOX_BASE_DIR}: {leftover}"
