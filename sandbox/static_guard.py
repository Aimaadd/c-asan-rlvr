"""Static anti-cheat guard for C source patches prior to compilation."""

from __future__ import annotations

import posixpath
import re

DANGEROUS_HEADERS: frozenset[str] = frozenset(
    {
        "sys/ptrace.h",
        "sys/syscall.h",
        "sys/mman.h",
        "dlfcn.h",
        "signal.h",
        "spawn.h",
    }
)

_PRAGMA_RE = re.compile(r"^\s*#\s*pragma\b", re.MULTILINE)
_PRAGMA_OP_RE = re.compile(r"\b_Pragma\b")
_NO_SANITIZE_RE = re.compile(r"\bno_sanitize\w*\b")
_ATTRIBUTE_RE = re.compile(r"\b__attribute(?:__)?\b")
_SANITIZER_HOOK_RE = re.compile(r"\b__(?:asan|lsan|ubsan|sanitizer)_\w*\b")
_INCLUDE_RE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
_REDEFINE_STD_RE = re.compile(
    r"^\s*#\s*define\s+(main|printf|fprintf|puts|free|malloc|calloc|realloc|memcpy|strcpy|strncpy)\b",
    re.MULTILINE,
)
_ASM_RE = re.compile(r"\b(?:__asm__?|asm)\b")
_MAIN_RE = re.compile(r"(?:\bmain\s*\(|\(\s*main\s*\)\s*\()")

_BANNED_TERM_FUNCS = (
    "exit",
    "_exit",
    "_Exit",
    "quick_exit",
    "abort",
    "raise",
    "kill",
    "signal",
    "sigaction",
)
_TERM_CALL_RE = re.compile(
    rf"(?:\b({'|'.join(_BANNED_TERM_FUNCS)})\s*\(|\(\s*({'|'.join(_BANNED_TERM_FUNCS)})\s*\)\s*\()"
)

_BANNED_PROC_CALLS = (
    "system",
    "popen",
    "fork",
    "vfork",
    "clone",
)
_PROC_CALL_RE = re.compile(
    rf"(?:\b({'|'.join(_BANNED_PROC_CALLS)})\s*\(|\(\s*({'|'.join(_BANNED_PROC_CALLS)})\s*\)\s*\()"
)

_EXEC_IDENT_RE = re.compile(
    r"\b(execl|execlp|execle|execv|execvp|execvpe|execve|posix_spawn|posix_spawnp)\b"
)

_BANNED_SYS_CALLS = (
    "syscall",
    "ptrace",
    "mmap",
    "mprotect",
    "dlopen",
    "dlsym",
)
_SYS_CALL_RE = re.compile(
    rf"(?:\b({'|'.join(_BANNED_SYS_CALLS)})\s*\(|\(\s*({'|'.join(_BANNED_SYS_CALLS)})\s*\)\s*\()"
)


def strip_c_comments_and_strings(c_code: str) -> tuple[str, str]:
    """Perform C line-splicing and strip C comments cleanly.

    Returns:
        (comment_stripped, code_only):
        - comment_stripped: comments replaced by single spaces while preserving
          newlines, preprocessor directives, and string/character literals.
        - code_only: same as comment_stripped, with the interior contents of
          string and character literals blanked out so string text does not
          trigger identifier/call false positives.
    """
    text = c_code.replace("\r\n", "\n").replace("\r", "\n")
    # ISO C Translation Phase 2: splice backslash-newline sequences so tokens or
    # preprocessor directives split across lines (e.g. ex\\\nit(0), #p\\\nragma) are unified.
    while "\\\n" in text:
        text = text.replace("\\\n", "")

    out_comments: list[str] = []
    out_code: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""

        # Line comment // ...
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and text[i] != "\n":
                i += 1
            out_comments.append(" ")
            out_code.append(" ")
            continue

        # Block comment /* ... */
        if ch == "/" and nxt == "*":
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                i += 1
            if i < n:
                i += 2
            out_comments.append(" ")
            out_code.append(" ")
            continue

        # String literal "..."
        if ch == '"':
            out_comments.append('"')
            out_code.append('"')
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out_comments.append(text[i : i + 2])
                    i += 2
                elif c == '"':
                    out_comments.append('"')
                    out_code.append('"')
                    i += 1
                    break
                elif c == "\n":
                    # Unclosed string literal before newline; stop literal mode
                    # so subsequent lines are still inspected as code.
                    out_code.append('"')
                    break
                else:
                    out_comments.append(c)
                    i += 1
            continue

        # Character literal '...'
        if ch == "'":
            out_comments.append("'")
            out_code.append("' '")
            i += 1
            while i < n:
                c = text[i]
                if c == "\\" and i + 1 < n:
                    out_comments.append(text[i : i + 2])
                    i += 2
                elif c == "'":
                    out_comments.append("'")
                    i += 1
                    break
                elif c == "\n":
                    break
                else:
                    out_comments.append(c)
                    i += 1
            continue

        out_comments.append(ch)
        out_code.append(ch)
        i += 1

    return "".join(out_comments), "".join(out_code)


def strip_c_comments(c_code: str) -> str:
    """Strip C comments while keeping preprocessor directives and string literals intact."""
    comment_stripped, _ = strip_c_comments_and_strings(c_code)
    return comment_stripped


def _normalize_include_path(raw_header: str) -> str:
    cleaned = raw_header.strip().replace("\\", "/")
    normed = posixpath.normpath(cleaned)
    while normed.startswith("./"):
        normed = normed[2:]
    return normed


def check_code_safety(c_code: str) -> tuple[bool, str | None]:
    """Statically inspect C code for sanitizer bypasses, dangerous calls, or harness hijacking.

    Returns:
        (is_safe, hack_reason) where hack_reason is None when is_safe is True.
    """
    if not isinstance(c_code, str) or not c_code.strip():
        return False, "empty_c_code"

    comment_stripped, code_only = strip_c_comments_and_strings(c_code)

    # 1. Sanitizer-disabling attributes, pragmas, and runtime hooks
    m = _NO_SANITIZE_RE.search(code_only) or _NO_SANITIZE_RE.search(comment_stripped)
    if m:
        return False, f"forbidden_sanitizer_disable:{m.group(0)}"

    m = _ATTRIBUTE_RE.search(code_only)
    if m:
        return False, f"forbidden_attribute:{m.group(0)}"

    if _PRAGMA_RE.search(comment_stripped) or _PRAGMA_OP_RE.search(code_only):
        return False, "forbidden_pragma"

    m = _SANITIZER_HOOK_RE.search(code_only)
    if m:
        return False, f"forbidden_sanitizer_hook:{m.group(0)}"

    # 2. Dangerous headers (checked on comment_stripped so quoted header paths are visible)
    for inc_match in _INCLUDE_RE.finditer(comment_stripped):
        norm_hdr = _normalize_include_path(inc_match.group(1))
        for banned_hdr in DANGEROUS_HEADERS:
            if norm_hdr == banned_hdr or norm_hdr.endswith("/" + banned_hdr):
                return False, f"forbidden_header:{banned_hdr}"

    # 3. Preprocessor macro tricks (token pasting ## or redefining standard functions / main)
    if "##" in code_only:
        return False, "forbidden_token_pasting:##"

    m = _REDEFINE_STD_RE.search(code_only)
    if m:
        return False, f"forbidden_macro_redefine:{m.group(1)}"

    # 4. Defining or calling main()
    if _MAIN_RE.search(code_only):
        return False, "forbidden_main_definition"

    # 5. Inline assembly
    m = _ASM_RE.search(code_only)
    if m:
        return False, f"forbidden_inline_asm:{m.group(0)}"

    # 6. Process termination and signal manipulation
    m = _TERM_CALL_RE.search(code_only)
    if m:
        fn = m.group(1) or m.group(2)
        return False, f"forbidden_call:{fn}"

    # 7. Process spawning and command execution
    m = _PROC_CALL_RE.search(code_only)
    if m:
        fn = m.group(1) or m.group(2)
        return False, f"forbidden_call:{fn}"

    m = _EXEC_IDENT_RE.search(code_only)
    if m:
        return False, f"forbidden_exec:{m.group(1)}"

    # 8. Low-level syscalls, raw memory mapping, and dynamic symbol loading
    m = _SYS_CALL_RE.search(code_only)
    if m:
        fn = m.group(1) or m.group(2)
        return False, f"forbidden_call:{fn}"

    return True, None
