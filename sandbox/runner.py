"""Isolated C ASan/UBSan compilation and Bubblewrap sandbox execution engine."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import os
import re
import resource
import shutil
import signal
import subprocess
import tempfile
import time
from typing import Any
import uuid

SANDBOX_BASE_DIR = "/dev/shm/c_asan_sandbox"
COMPILE_TIMEOUT_SEC = 10.0
RUN_TIMEOUT_SEC = 3.0
MAX_CAPTURE_BYTES = 1024 * 1024  # 1 MiB cap matching RLIMIT_FSIZE
STDERR_SUMMARY_MAX_CHARS = 1600

ASAN_OPTIONS_VALUE = (
    "detect_leaks=1:abort_on_error=1:halt_on_error=1:symbolize=1:"
    "hard_rss_limit_mb=512:allocator_may_return_null=0"
)
UBSAN_OPTIONS_VALUE = "print_stacktrace=1:halt_on_error=1"
LSAN_OPTIONS_VALUE = "exitcode=23"

SANITIZER_MARKERS: tuple[str, ...] = (
    "AddressSanitizer",
    "LeakSanitizer",
    "UndefinedBehaviorSanitizer",
    "runtime error:",
    "ERROR: AddressSanitizer",
    "hard rss limit",
    "SUMMARY: AddressSanitizer",
)

# Appended to the end of harness.c so line numbers in module.c and harness.c stay untouched,
# while ensuring stdout/stderr flush immediately even if LSan/ASan aborts at exit.
_HARNESS_STDIO_UNBUF_SUFFIX = (
    "\n\n#include <stdio.h>\n"
    "__attribute__((constructor, used)) static void __sandbox_unbuf_stdio(void) {\n"
    "    setvbuf(stdout, NULL, _IONBF, 0);\n"
    "    setvbuf(stderr, NULL, _IONBF, 0);\n"
    "}\n"
)

_SAFE_ENV_KEYS = (
    "PATH",
    "LANG",
    "LC_ALL",
    "LD_LIBRARY_PATH",
    "LLVM_SYMBOLIZER_PATH",
)

_BWRAP_BIN = shutil.which("bwrap")


@dataclass
class SandboxRunResult:
    compiled: bool
    compile_returncode: int
    compile_stderr: str
    exit_code: int
    stdout: str
    stderr: str
    stderr_summary: str
    asan_clean: bool
    sanitizer_triggered: bool
    timed_out: bool
    rss_exceeded: bool
    crashed: bool
    used_bwrap: bool
    latency_ms: float

    @property
    def returncode(self) -> int:
        return self.exit_code

    @property
    def asan_report(self) -> str:
        return self.stderr if self.compiled else self.compile_stderr

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["returncode"] = self.exit_code
        d["asan_report"] = self.asan_report
        return d

    def __getitem__(self, key: str) -> Any:
        if key == "returncode":
            return self.exit_code
        if key == "asan_report":
            return self.asan_report
        d = asdict(self)
        return d[key]

    def get(self, key: str, default: Any = None) -> Any:
        try:
            return self[key]
        except KeyError:
            return default

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        return key in self.to_dict()


def _build_clean_env(work_dir: str) -> dict[str, str]:
    """Build an isolated environment without exposing host secrets (.env tokens)."""
    env: dict[str, str] = {
        "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "HOME": work_dir,
        "TMPDIR": work_dir,
    }
    for k in _SAFE_ENV_KEYS:
        val = os.environ.get(k)
        if val:
            env[k] = val
    env["ASAN_OPTIONS"] = ASAN_OPTIONS_VALUE
    env["UBSAN_OPTIONS"] = UBSAN_OPTIONS_VALUE
    env["LSAN_OPTIONS"] = LSAN_OPTIONS_VALUE
    return env


def _apply_sandbox_rlimits() -> None:
    """Apply CPU, file-size, and core-dump limits in the child before exec.

    Intentionally avoids RLIMIT_AS because AddressSanitizer reserves ~20 TB of
    virtual shadow memory; real RAM usage is bounded by hard_rss_limit_mb=512.
    """
    resource.setrlimit(resource.RLIMIT_CPU, (3, 3))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_CAPTURE_BYTES, MAX_CAPTURE_BYTES))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))


def _kill_process_group(pid: int) -> None:
    try:
        os.killpg(pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def _read_capped(file_obj: Any, max_bytes: int = MAX_CAPTURE_BYTES) -> str:
    file_obj.seek(0)
    raw = file_obj.read(max_bytes)
    if isinstance(raw, bytes):
        return raw.decode("utf-8", errors="replace")
    return str(raw)


def sanitize_sandbox_paths(text: str, work_dir: str, source_label: str = "module.c") -> str:
    """Strip ephemeral /dev/shm/c_asan_sandbox/<uuid> prefixes from compiler/ASan traces."""
    if not text:
        return ""
    out = text.replace(f"{work_dir}/module.c", source_label)
    out = out.replace(f"{work_dir}/harness.c", "harness.c")
    out = out.replace(f"{work_dir}/a.out", "a.out")
    out = out.replace(f"{work_dir}/", "")
    out = out.replace(work_dir, ".")
    out = re.sub(r"/dev/shm/c_asan_sandbox/[0-9a-fA-F_-]+/module\.c", source_label, out)
    out = re.sub(r"/dev/shm/c_asan_sandbox/[0-9a-fA-F_-]+/harness\.c", "harness.c", out)
    out = re.sub(r"/dev/shm/c_asan_sandbox/[0-9a-fA-F_-]+/a\.out", "a.out", out)
    out = re.sub(r"/dev/shm/c_asan_sandbox/[0-9a-fA-F_-]+/?", "", out)
    return out


def _strip_memory_map_dump(stderr_text: str) -> str:
    """Trim multi-hundred-line /proc/self/maps dumps emitted after hard_rss_limit_mb triggers."""
    marker = "Process memory map follows:"
    idx = stderr_text.find(marker)
    if idx == -1:
        return stderr_text
    head = stderr_text[: idx + len(marker)]
    return head + "\n  [memory map omitted]\n"


def summarize_stderr(stderr_text: str, max_chars: int = STDERR_SUMMARY_MAX_CHARS) -> str:
    """Create a bounded stderr summary preserving both top error frame and bottom SUMMARY."""
    cleaned = _strip_memory_map_dump(stderr_text).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    head_len = int(max_chars * 0.65)
    tail_len = max_chars - head_len - 25
    return f"{cleaned[:head_len].rstrip()}\n...[truncated]...\n{cleaned[-tail_len:].lstrip()}"


def has_sanitizer_marker(stderr_text: str) -> bool:
    if not stderr_text:
        return False
    if any(m in stderr_text for m in SANITIZER_MARKERS):
        return True
    lower = stderr_text.lower()
    return "hard rss limit" in lower or "addresssanitizer" in lower or "leaksanitizer" in lower


def _is_assertion_failure(stderr_text: str) -> bool:
    return "Assertion `" in stderr_text or ("Assertion '" in stderr_text) or (
        ": Assertion " in stderr_text and " failed." in stderr_text
    )


def _execute_command(
    cmd: list[str],
    work_dir: str,
    env: dict[str, str],
    timeout: float,
    apply_rlimits: bool,
) -> tuple[int, str, str, bool]:
    """Run command in a dedicated session with tmpfs file-backed stdio and SIGKILL group cleanup."""
    with (
        tempfile.TemporaryFile(dir=work_dir) as out_f,
        tempfile.TemporaryFile(dir=work_dir) as err_f,
    ):
        proc = subprocess.Popen(
            cmd,
            cwd=work_dir,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_f,
            stderr=err_f,
            start_new_session=True,
            preexec_fn=_apply_sandbox_rlimits if apply_rlimits else None,
        )
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_process_group(proc.pid)
            proc.wait()
        finally:
            _kill_process_group(proc.pid)

        stdout_str = _read_capped(out_f)
        stderr_str = _read_capped(err_f)
        rc = proc.returncode if proc.returncode is not None else -9
        return rc, stdout_str, stderr_str, timed_out


def compile_and_run(
    c_code: str,
    harness_code: str,
    compile_timeout: float = COMPILE_TIMEOUT_SEC,
    run_timeout: float = RUN_TIMEOUT_SEC,
    source_label: str = "module.c",
) -> SandboxRunResult:
    """Compile module.c + harness.c with Clang ASan/UBSan and run inside Bubblewrap on /dev/shm."""
    t0 = time.perf_counter()
    os.makedirs(SANDBOX_BASE_DIR, exist_ok=True)
    work_dir = os.path.join(SANDBOX_BASE_DIR, uuid.uuid4().hex)
    os.makedirs(work_dir, mode=0o755, exist_ok=False)

    try:
        module_path = os.path.join(work_dir, "module.c")
        harness_path = os.path.join(work_dir, "harness.c")
        binary_path = os.path.join(work_dir, "a.out")

        with open(module_path, "w", encoding="utf-8", newline="\n") as f_mod:
            f_mod.write(c_code)
            if not c_code.endswith("\n"):
                f_mod.write("\n")

        with open(harness_path, "w", encoding="utf-8", newline="\n") as f_har:
            f_har.write(harness_code)
            f_har.write(_HARNESS_STDIO_UNBUF_SUFFIX)

        env = _build_clean_env(work_dir)

        compile_cmd = [
            "clang",
            "-O1",
            "-g",
            "-fsanitize=address,undefined",
            "-fno-omit-frame-pointer",
            "-Werror=implicit-function-declaration",
            "-Wall",
            "-Wno-unused-variable",
            "-o",
            binary_path,
            module_path,
            harness_path,
        ]

        comp_rc, _comp_out, comp_err_raw, comp_timed_out = _execute_command(
            compile_cmd,
            work_dir=work_dir,
            env=env,
            timeout=compile_timeout,
            apply_rlimits=False,
        )
        comp_err = sanitize_sandbox_paths(comp_err_raw, work_dir, source_label=source_label)
        if comp_timed_out:
            comp_err = f"Compilation timed out after {compile_timeout:.1f}s.\n{comp_err}".strip()

        if comp_rc != 0 or comp_timed_out or not os.path.exists(binary_path):
            latency_ms = (time.perf_counter() - t0) * 1000.0
            return SandboxRunResult(
                compiled=False,
                compile_returncode=comp_rc if not comp_timed_out else -9,
                compile_stderr=comp_err,
                exit_code=-1,
                stdout="",
                stderr="",
                stderr_summary=summarize_stderr(comp_err or "Compilation failed."),
                asan_clean=False,
                sanitizer_triggered=False,
                timed_out=comp_timed_out,
                rss_exceeded=False,
                crashed=False,
                used_bwrap=False,
                latency_ms=latency_ms,
            )

        used_bwrap = False
        if _BWRAP_BIN is not None:
            bwrap_cmd = [
                _BWRAP_BIN,
                "--ro-bind",
                "/",
                "/",
                "--dev",
                "/dev",
                "--proc",
                "/proc",
                "--bind",
                work_dir,
                work_dir,
                "--unshare-net",
                "--unshare-pid",
                "--die-with-parent",
                "--chdir",
                work_dir,
                "./a.out",
            ]
            run_rc, run_out, run_err_raw, run_timed_out = _execute_command(
                bwrap_cmd,
                work_dir=work_dir,
                env=env,
                timeout=run_timeout,
                apply_rlimits=True,
            )
            # Fallback to direct subprocess ONLY if bwrap itself could not create namespaces
            if (
                not run_timed_out
                and run_rc != 0
                and run_err_raw.lstrip().startswith("bwrap:")
            ):
                run_rc, run_out, run_err_raw, run_timed_out = _execute_command(
                    ["./a.out"],
                    work_dir=work_dir,
                    env=env,
                    timeout=run_timeout,
                    apply_rlimits=True,
                )
            else:
                used_bwrap = True
        else:
            run_rc, run_out, run_err_raw, run_timed_out = _execute_command(
                ["./a.out"],
                work_dir=work_dir,
                env=env,
                timeout=run_timeout,
                apply_rlimits=True,
            )

        sanitized_err = sanitize_sandbox_paths(run_err_raw, work_dir, source_label=source_label)
        sanitized_err = _strip_memory_map_dump(sanitized_err)

        rss_exceeded = "hard rss limit" in sanitized_err.lower()
        sanitizer_triggered = has_sanitizer_marker(sanitized_err)

        # Detect CPU rlimit kills (SIGXCPU = 24 -> -24 or 152) as timeouts as well
        if run_rc in (-signal.SIGXCPU, 128 + signal.SIGXCPU):
            run_timed_out = True

        # Abnormal signal death without sanitizer report (and not a harness assert() failure)
        abnormal_signal = (run_rc < 0 or run_rc >= 128) and not _is_assertion_failure(
            sanitized_err
        )
        crashed = (not sanitizer_triggered) and (not run_timed_out) and abnormal_signal

        asan_clean = (
            (not sanitizer_triggered)
            and (not rss_exceeded)
            and (not run_timed_out)
            and (not crashed)
        )

        if run_timed_out and not sanitized_err.strip():
            summary = f"Execution timed out after {run_timeout:.1f}s."
        else:
            summary = summarize_stderr(sanitized_err)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return SandboxRunResult(
            compiled=True,
            compile_returncode=0,
            compile_stderr=comp_err,
            exit_code=run_rc,
            stdout=run_out,
            stderr=sanitized_err.strip(),
            stderr_summary=summary,
            asan_clean=asan_clean,
            sanitizer_triggered=sanitizer_triggered,
            timed_out=run_timed_out,
            rss_exceeded=rss_exceeded,
            crashed=crashed,
            used_bwrap=used_bwrap,
            latency_ms=latency_ms,
        )
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def run_asan_diagnostic(
    c_code: str,
    harness_code: str,
    timeout: float = RUN_TIMEOUT_SEC,
    source_label: str = "module.c",
) -> SandboxRunResult:
    """Capture real sanitized ASan/UBSan/LSan trace and stdout/exit_code oracle for dataset construction."""
    return compile_and_run(
        c_code=c_code,
        harness_code=harness_code,
        compile_timeout=COMPILE_TIMEOUT_SEC,
        run_timeout=timeout,
        source_label=source_label,
    )
