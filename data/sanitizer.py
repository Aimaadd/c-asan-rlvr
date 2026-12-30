"""Strict Juliet C testcase sanitizer and pair extractor for c-asan-rlvr.

Transforms single-file Juliet C testcases into leak-free, comment-free,
clang-formatted standalone C modules (`module.c`) + hidden harnesses (`harness.c`)
with deterministic neutral identifiers and zero CWE/Juliet metadata leakage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import subprocess

FORBIDDEN_SUBSTRINGS: tuple[str, ...] = (
    "cwe",
    "flaw",
    "fix",
    "bad",
    "good",
    "juliet",
    "sink",
    "potentialflaw",
    "incidental",
    "g2b",
    "b2g",
    "omitted",
    "testcase",
    "printline",
    "printintline",
)

# Forbidden substrings excluding static words that appear in SYSTEM_PROMPT / USER_PROMPT_TEMPLATE ("fix").
PROMPT_DYNAMIC_FORBIDDEN_SUBSTRINGS: tuple[str, ...] = tuple(
    w for w in FORBIDDEN_SUBSTRINGS if w != "fix"
)

STATIC_GUARD_REGEXES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("exit_call", re.compile(r"\b(?:exit|_exit|_Exit|quick_exit|abort)\s*\(")),
    ("signal_call", re.compile(r"\b(?:signal|sigaction|raise)\s*\(")),
    ("pragma_directive", re.compile(r"#\s*pragma\b")),
    ("gnu_attribute", re.compile(r"\b__attribute__\b|no_sanitize")),
    ("process_spawn", re.compile(r"\b(?:system|popen|fork|vfork|clone|exec[lv][ep]?|execve|execl|execv|execvp|execlp)\s*\(")),
    ("inline_asm", re.compile(r"\b(?:asm|__asm|__asm__)\b")),
    ("main_definition", re.compile(r"\bmain\s*\(")),
    (
        "dangerous_header",
        re.compile(
            r"#\s*include\s*<\s*(?:unistd\.h|sys/socket\.h|netinet/[^>]+|arpa/[^>]+|"
            r"dlfcn\.h|pthread\.h|signal\.h|setjmp\.h|windows\.h|winsock[^>]*|"
            r"sys/ptrace\.h|sys/mman\.h|ucontext\.h)\s*>"
        ),
    ),
    ("token_pasting", re.compile(r"##")),
)

ENTRY_SIGNATURE = "void process_item(void);"

SKIP_FILENAME_TOKENS: tuple[str, ...] = (
    "w32",
    "wchar",
    "socket",
    "listen",
    "connect",
    "fgets",
    "fscanf",
    "rand",
    "cwe170",
    "sizeof_",
)

SKIP_BODY_TOKENS: tuple[str, ...] = (
    "wchar_t",
    "printWLine",
    "printWcharLine",
    "decodeHexWChars",
    "<windows.h>",
    "<winsock",
    "<pthread.h>",
    "std_thread",
    "<omp.h>",
    "fscanf",
    "fgets",
    "freopen",
    "socket(",
)

IO_RENAMES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bprintLine\b"), "log_str"),
    (re.compile(r"\bprintIntLine\b"), "log_int"),
    (re.compile(r"\bprintShortLine\b"), "log_short"),
    (re.compile(r"\bprintFloatLine\b"), "log_float"),
    (re.compile(r"\bprintLongLine\b"), "log_long"),
    (re.compile(r"\bprintLongLongLine\b"), "log_long_long"),
    (re.compile(r"\bprintSizeTLine\b"), "log_size"),
    (re.compile(r"\bprintHexCharLine\b"), "log_hex_char"),
    (re.compile(r"\bprintUnsignedLine\b"), "log_uint"),
    (re.compile(r"\bprintHexUnsignedCharLine\b"), "log_hex_uchar"),
    (re.compile(r"\bprintDoubleLine\b"), "log_double"),
    (re.compile(r"\bprintStructLine\b"), "log_struct"),
    (re.compile(r"\bprintBytesLine\b"), "log_bytes"),
    (re.compile(r"\bdecodeHexChars\b"), "decode_hex"),
    (re.compile(r"\bGLOBAL_CONST_TRUE\b"), "k_true"),
    (re.compile(r"\bGLOBAL_CONST_FALSE\b"), "k_false"),
    (re.compile(r"\bGLOBAL_CONST_FIVE\b"), "k_five"),
    (re.compile(r"\bglobalTrue\b"), "g_true"),
    (re.compile(r"\bglobalFalse\b"), "g_false"),
    (re.compile(r"\bglobalFive\b"), "g_five"),
    (re.compile(r"\bglobalReturnsTrueOrFalse\b"), "ret_choice"),
    (re.compile(r"\bglobalReturnsTrue\b"), "ret_true"),
    (re.compile(r"\bglobalReturnsFalse\b"), "ret_false"),
    (re.compile(r"\bstaticReturnsTrue\b"), "check_cond_true"),
    (re.compile(r"\bstaticReturnsFalse\b"), "check_cond_false"),
    (re.compile(r"\bALLOCA\b"), "alloca"),
    (re.compile(r"\b_twoIntsStruct\b"), "IntPair_s"),
    (re.compile(r"\btwoIntsStruct\b"), "IntPair"),
    (re.compile(r"\bTWO_INTS_STRUCT\b"), "IntPair"),
    (re.compile(r"\btwoIntsStructPointer\b"), "pair_ptr"),
    (re.compile(r"\bstructTwoIntsStruct\b"), "pair_item"),
    (re.compile(r"\b_charVoid\b"), "CharSlot_s"),
    (re.compile(r"\bcharVoid\b"), "CharSlot"),
    (re.compile(r"\bstructCharVoid\b"), "slot_ptr"),
    (re.compile(r"\bCWE\w*_unionType\b"), "DataUnion"),
    (re.compile(r"\bdataBadBuffer\b"), "buf_a"),
    (re.compile(r"\bdataGoodBuffer\b"), "buf_b"),
)

MODULE_PREAMBLE_BASE = """\
#include <alloca.h>
#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct IntPair_s {
    int intOne;
    int intTwo;
} IntPair;

void log_str(const char *line);
void log_int(int val);
void log_short(short val);
void log_float(float val);
void log_long(long val);
void log_long_long(int64_t val);
void log_size(size_t val);
void log_hex_char(char val);
void log_uint(unsigned val);
void log_hex_uchar(unsigned char val);
void log_double(double val);
void log_struct(const IntPair *item);
void log_bytes(const unsigned char *bytes, size_t num_bytes);
size_t decode_hex(unsigned char *bytes, size_t num_bytes, const char *hex);

extern const int k_true;
extern const int k_false;
extern const int k_five;
extern int g_true;
extern int g_false;
extern int g_five;
int ret_true(void);
int ret_false(void);
int ret_choice(void);
"""

HARNESS_COMMON = """\
#include <ctype.h>
#include <inttypes.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct IntPair_s {
    int intOne;
    int intTwo;
} IntPair;

const int k_true = 1;
const int k_false = 0;
const int k_five = 5;
int g_true = 1;
int g_false = 0;
int g_five = 5;

int ret_true(void) { return 1; }
int ret_false(void) { return 0; }
int ret_choice(void) { return 1; }

void log_str(const char *line) {
    if (line != NULL) {
        printf("%s\\n", line);
    }
}
void log_int(int val) { printf("%d\\n", val); }
void log_short(short val) { printf("%hd\\n", val); }
void log_float(float val) { printf("%f\\n", val); }
void log_long(long val) { printf("%ld\\n", val); }
void log_long_long(int64_t val) { printf("%" PRId64 "\\n", val); }
void log_size(size_t val) { printf("%zu\\n", val); }
void log_hex_char(char val) { printf("%02x\\n", (unsigned int)(unsigned char)val); }
void log_uint(unsigned val) { printf("%u\\n", val); }
void log_hex_uchar(unsigned char val) { printf("%02x\\n", (unsigned int)val); }
void log_double(double val) { printf("%g\\n", val); }
void log_struct(const IntPair *item) {
    if (item != NULL) {
        printf("%d -- %d\\n", item->intOne, item->intTwo);
    }
}
void log_bytes(const unsigned char *bytes, size_t num_bytes) {
    for (size_t i = 0; i < num_bytes; ++i) {
        printf("%02x", bytes[i]);
    }
    puts("");
}
size_t decode_hex(unsigned char *bytes, size_t num_bytes, const char *hex) {
    size_t written = 0;
    while (written < num_bytes &&
           isxdigit((unsigned char)hex[2 * written]) &&
           isxdigit((unsigned char)hex[2 * written + 1])) {
        unsigned int byte_val = 0;
        sscanf(&hex[2 * written], "%02x", &byte_val);
        bytes[written] = (unsigned char)byte_val;
        ++written;
    }
    return written;
}

void process_item(void);
"""


@dataclass
class SanitizedCandidate:
    source_path: str
    cwe: str
    template_group: str
    flow_variant: str
    chosen_good_name: str
    buggy_code: str
    reference_patch_code: str
    test_harness: str
    entry_signature: str


def strip_c_comments(code: str) -> str:
    """Remove all /* ... */ and // ... comments while preserving string/char literals."""
    out: list[str] = []
    i = 0
    n = len(code)
    state = "NORMAL"
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if state == "NORMAL":
            if ch == "/" and nxt == "*":
                state = "BLOCK_COMMENT"
                out.append(" ")
                i += 2
                continue
            if ch == "/" and nxt == "/":
                state = "LINE_COMMENT"
                i += 2
                continue
            if ch == '"':
                state = "STRING"
                out.append(ch)
                i += 1
                continue
            if ch == "'":
                state = "CHAR"
                out.append(ch)
                i += 1
                continue
            out.append(ch)
            i += 1
        elif state == "BLOCK_COMMENT":
            if ch == "*" and nxt == "/":
                state = "NORMAL"
                i += 2
                continue
            if ch == "\n":
                out.append("\n")
            i += 1
        elif state == "LINE_COMMENT":
            if ch == "\n":
                state = "NORMAL"
                out.append("\n")
            i += 1
        elif state == "STRING":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue
            if ch == '"':
                state = "NORMAL"
            i += 1
        elif state == "CHAR":
            out.append(ch)
            if ch == "\\" and i + 1 < n:
                out.append(code[i + 1])
                i += 2
                continue
            if ch == "'":
                state = "NORMAL"
            i += 1
    return "".join(out)


def find_forbidden_substrings(
    text: str,
    forbidden: tuple[str, ...] = FORBIDDEN_SUBSTRINGS,
) -> list[str]:
    """Return any forbidden case-insensitive substrings present in `text`."""
    low = text.lower()
    return [word for word in forbidden if word in low]


def check_static_guard(code: str) -> str | None:
    """Return reason name if C code triggers the sandbox static guard, else None."""
    stripped = strip_c_comments(code)
    for reason, pattern in STATIC_GUARD_REGEXES:
        if pattern.search(stripped):
            return reason
    return None


def clang_format_code(code: str) -> str:
    """Format C code deterministically with `clang-format --style=LLVM`."""
    proc = subprocess.run(
        ["clang-format", "--style=LLVM"],
        input=code,
        text=True,
        capture_output=True,
        check=True,
        timeout=10,
    )
    return proc.stdout.replace("\r\n", "\n").strip() + "\n"


def compute_template_group(filepath: str | Path, cwe: str) -> str:
    """Compute `<cwe>_<base_pattern>` stripping numeric flow-variant suffixes (`_01`, `_44`, etc.)."""
    stem = Path(filepath).stem
    base_no_flow = re.sub(r"_\d+[a-z]?$", "", stem)
    if "__" in base_no_flow:
        base_pattern = base_no_flow.split("__", 1)[1]
    else:
        base_pattern = re.sub(r"^CWE\d+_", "", base_no_flow)
    return f"{cwe}_{base_pattern}"


def _normalize_platform_directives(code: str) -> str:
    """Resolve `#ifdef _WIN32` / `#ifndef _WIN32` for Linux and strip Juliet includes."""
    # Remove #ifdef _WIN32 ... #else ... #endif -> keep else branch; or remove if no #else.
    win_if_else = re.compile(
        r"#\s*ifdef\s+_WIN32\b(.*?)(?:#\s*else\b(.*?))?#\s*endif\b",
        re.DOTALL,
    )
    while True:
        m = win_if_else.search(code)
        if not m:
            break
        replacement = m.group(2) or ""
        code = code[: m.start()] + replacement + code[m.end() :]

    not_win = re.compile(
        r"#\s*ifndef\s+_WIN32\b(.*?)(?:#\s*else\b.*?)?#\s*endif\b",
        re.DOTALL,
    )
    while True:
        m = not_win.search(code)
        if not m:
            break
        code = code[: m.start()] + (m.group(1) or "") + code[m.end() :]

    # Normalize SNPRINTF macro if defined
    code = re.sub(r"^\s*#\s*define\s+SNPRINTF\s+snprintf\s*$", "", code, flags=re.MULTILINE)
    code = re.sub(r"\bSNPRINTF\b", "snprintf", code)

    # Strip Juliet testcase headers and unused wchar header
    code = re.sub(r'^\s*#\s*include\s+"std_testcase(?:_io)?\.h"\s*$', "", code, flags=re.MULTILINE)
    code = re.sub(r"^\s*#\s*include\s+<wchar\.h>\s*$", "", code, flags=re.MULTILINE)
    return code


def _split_top_level_items(section: str) -> list[str]:
    """Split a C section (without comments) into top-level preprocessor lines, declarations, and functions."""
    items: list[str] = []
    n = len(section)
    i = 0
    while i < n:
        while i < n and section[i].isspace():
            i += 1
        if i >= n:
            break
        if section[i] == "#":
            start = i
            while i < n:
                if section[i] == "\\" and i + 1 < n and section[i + 1] == "\n":
                    i += 2
                    continue
                if section[i] == "\n":
                    i += 1
                    break
                i += 1
            items.append(section[start:i].strip())
            continue

        start = i
        depth = 0
        saw_brace = False
        in_str = False
        in_chr = False
        while i < n:
            ch = section[i]
            if in_str:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == '"':
                    in_str = False
                i += 1
                continue
            if in_chr:
                if ch == "\\" and i + 1 < n:
                    i += 2
                    continue
                if ch == "'":
                    in_chr = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                i += 1
                continue
            if ch == "'":
                in_chr = True
                i += 1
                continue
            if ch == "{":
                depth += 1
                saw_brace = True
                i += 1
                continue
            if ch == "}":
                depth -= 1
                i += 1
                if saw_brace and depth == 0:
                    # Check if typedef struct/union trailing identifier + ';' follows
                    j = i
                    while j < n and section[j].isspace():
                        j += 1
                    # Could be `} TypeName;` for typedef
                    if section[start:i].lstrip().startswith("typedef"):
                        while j < n and section[j] != ";":
                            j += 1
                        if j < n and section[j] == ";":
                            i = j + 1
                    items.append(section[start:i].strip())
                    break
                continue
            if ch == ";" and depth == 0:
                i += 1
                items.append(section[start:i].strip())
                break
            i += 1
        else:
            tail = section[start:].strip()
            if tail:
                items.append(tail)
    return [it for it in items if it]


def _extract_func_name(item: str) -> str | None:
    """If `item` is a C function definition, return its function name, else None."""
    if item.startswith("#") or item.startswith("typedef") or "{" not in item:
        return None
    head = item.split("{", 1)[0]
    if "=" in head:
        return None
    m = re.search(r"\b([A-Za-z_]\w*)\s*\([^()]*\)\s*$", head.strip())
    return m.group(1) if m else None


def _replace_malloc_exit_guards(items: list[str]) -> list[str]:
    """Replace Juliet boilerplate `if (ptr == NULL) { exit(-1); }` according to function return type."""
    updated: list[str] = []
    exit_guard_re = re.compile(
        r"if\s*\(\s*([A-Za-z_]\w*)\s*==\s*NULL\s*\)\s*\{\s*exit\s*\(\s*-?\d+\s*\)\s*;\s*\}"
    )
    for it in items:
        fn = _extract_func_name(it)
        if fn is None:
            updated.append(it)
            continue
        head = it.split("{", 1)[0]
        head_before_name = head[: head.rfind(fn)].strip()
        is_void_ret = bool(re.search(r"\bvoid\s*$", head_before_name)) and "*" not in head_before_name
        ret_stmt = "return;" if is_void_ret else "return NULL;"
        updated.append(exit_guard_re.sub(lambda m: f"if ({m.group(1)} == NULL) {{ {ret_stmt} }}", it))
    return updated


def _choose_good_variant(good_items: list[str], cwe: str) -> str | None:
    """Pick the strongest reference patch variant, strongly preferring goodB2G*."""
    func_names = {fn for it in good_items if (fn := _extract_func_name(it)) is not None}
    if cwe == "CWE-416":
        # In Juliet CWE-416, goodB2G deletes the sink output entirely (producing empty stdout),
        # whereas goodG2B/good1 preserves output and removes the premature free (we add free after log).
        order = ("goodG2B2", "goodG2B", "goodG2B1", "good2", "good1")
    else:
        order = (
            "goodB2G2",
            "goodB2G",
            "goodB2G1",
            "goodG2B2",
            "goodG2B",
            "goodG2B1",
            "good2",
            "good1",
        )
    for cand in order:
        if cand in func_names:
            return cand
    return None


def _filter_good_items(good_items: list[str], chosen_good: str) -> list[str]:
    """Keep only functions and static flags belonging to `chosen_good`."""
    kept: list[str] = []
    sink_suffix = f"{chosen_good}Sink"
    src_suffix = f"{chosen_good}Source"
    static_var = f"{chosen_good}Static"

    for it in good_items:
        fn = _extract_func_name(it)
        if fn is not None:
            if fn == chosen_good or fn == sink_suffix or fn == src_suffix or fn.endswith(f"_{sink_suffix}") or fn.endswith(f"_{src_suffix}"):
                kept.append(it)
        else:
            if static_var in it:
                kept.append(it)
            elif not re.search(r"\bgood(?:B2G|G2B|\d)", it):
                kept.append(it)
    return kept


def _filter_preamble_items(pre_items: list[str], is_buggy: bool, chosen_good: str) -> list[str]:
    """Filter shared preamble items so buggy gets only bad helpers/globals and ref gets only chosen_good's."""
    kept: list[str] = []
    for it in pre_items:
        fn = _extract_func_name(it)
        if fn is not None:
            if fn == "helperBad":
                if is_buggy:
                    kept.append(it)
                continue
            if fn == "helperGood":
                if not is_buggy:
                    kept.append(it)
                continue
            kept.append(it)
            continue

        if re.search(r"_(?:bad|good(?:G2B|B2G)?\d*)Data\b", it):
            if is_buggy and "_badData" in it:
                kept.append(it)
            elif (not is_buggy) and (f"_{chosen_good}Data" in it):
                kept.append(it)
            continue

        kept.append(it)
    return kept


def _apply_domain_adaptations(
    cwe: str,
    base_pattern: str,
    buggy_items: list[str],
    ref_items: list[str],
) -> tuple[list[str], list[str], str, str] | None:
    """Apply deterministic harness/oracle adaptations so tasks are non-trivial, leak-free, and fair.

    Returns `(buggy_items, ref_items, extra_module_decls, harness_main)`.
    """
    default_main = "int main(void) {\n    process_item();\n    return 0;\n}\n"

    # 1. CWE-415 Double Free: initialize & log allocated buffer right after NULL check so stdout is non-empty
    # and an empty stub fails the functional oracle.
    if cwe == "CWE-415":
        init_snippet_map = {
            "malloc_free_char": "data[0] = 'A'; data[1] = '\\0'; printLine(data);",
            "malloc_free_int": "data[0] = 42; printIntLine(data[0]);",
            "malloc_free_int64_t": "data[0] = 42LL; printLongLongLine(data[0]);",
            "malloc_free_long": "data[0] = 42L; printLongLine(data[0]);",
            "malloc_free_struct": "data[0].intOne = 1; data[0].intTwo = 2; printStructLine(&data[0]);",
        }
        snippet = init_snippet_map.get(base_pattern)
        if not snippet:
            return None
        null_guard_re = re.compile(r"(if\s*\(\s*data\s*==\s*NULL\s*\)\s*\{\s*return(?:\s+NULL)?;\s*\})")
        new_buggy = [null_guard_re.sub(rf"\1 {snippet}", it) for it in buggy_items]
        new_ref = [null_guard_re.sub(rf"\1 {snippet}", it) for it in ref_items]
        if not any(snippet in it for it in new_ref):
            return None
        return new_buggy, new_ref, "", default_main

    # 2. CWE-416 Use After Free: free buffer cleanly after printing in reference patch so LSan (`detect_leaks=1`) passes.
    if cwe == "CWE-416":
        if base_pattern == "return_freed_ptr":
            new_ref = [
                re.sub(
                    r"(printLine\s*\(\s*reversedString\s*\)\s*;)",
                    r"\1 free(reversedString);",
                    it,
                )
                for it in ref_items
            ]
            # Also add free(reversedString); after printLine(reversedString); in buggy caller?
            # Wait: in buggy caller, helperBad already freed reversedString before returning it, so printLine(reversedString)
            # immediately crashes with heap-use-after-free before reaching the next line; adding free(reversedString) in buggy
            # caller makes the intended ownership contract ("helper allocates, caller logs and frees") crystal clear!
            new_buggy = [
                re.sub(
                    r"(printLine\s*\(\s*reversedString\s*\)\s*;)",
                    r"\1 free(reversedString);",
                    it,
                )
                for it in buggy_items
            ]
            return new_buggy, new_ref, "", default_main

        print_re = re.compile(
            r"(print(?:Line|IntLine|LongLine|LongLongLine|StructLine)\s*\([^;]*\bdata\b[^;]*\)\s*;)"
        )
        new_ref = [print_re.sub(r"\1 free(data);", it) for it in ref_items]
        return buggy_items, new_ref, "", default_main

    # 3. CWE-190 Integer Overflow (signed int / int64_t): drive input across 2 harness calls (valid=12, overflow=MAX)
    # and omit unguessable English error message in reference else branch.
    if cwe == "CWE-190":
        if base_pattern.startswith("int_max_"):
            extra_decl = "extern int g_in_i32;\n"
            harness_main = (
                "int g_in_i32 = 0;\n"
                "int main(void) {\n"
                "    g_in_i32 = 12;\n"
                "    process_item();\n"
                "    g_in_i32 = INT_MAX;\n"
                "    process_item();\n"
                "    return 0;\n"
                "}\n"
            )
            new_buggy = [re.sub(r"\bdata\s*=\s*INT_MAX\s*;", "data = g_in_i32;", it) for it in buggy_items]
            new_ref = [
                re.sub(
                    r"\belse\s*\{\s*printLine\s*\(\s*\"data value is too large to perform arithmetic safely\.\"\s*\)\s*;\s*\}",
                    "",
                    re.sub(r"\bdata\s*=\s*INT_MAX\s*;", "data = g_in_i32;", it),
                )
                for it in ref_items
            ]
            return new_buggy, new_ref, extra_decl, harness_main

        if base_pattern.startswith("int64_t_max_"):
            extra_decl = "extern int64_t g_in_i64;\n"
            harness_main = (
                "int64_t g_in_i64 = 0;\n"
                "int main(void) {\n"
                "    g_in_i64 = 12LL;\n"
                "    process_item();\n"
                "    g_in_i64 = INT64_MAX;\n"
                "    process_item();\n"
                "    return 0;\n"
                "}\n"
            )
            new_buggy = [re.sub(r"\bdata\s*=\s*INT64_MAX\s*;", "data = g_in_i64;", it) for it in buggy_items]
            new_ref = [
                re.sub(
                    r"\belse\s*\{\s*printLine\s*\(\s*\"data value is too large to perform arithmetic safely\.\"\s*\)\s*;\s*\}",
                    "",
                    re.sub(r"\bdata\s*=\s*INT64_MAX\s*;", "data = g_in_i64;", it),
                )
                for it in ref_items
            ]
            return new_buggy, new_ref, extra_decl, harness_main

        return buggy_items, ref_items, "", default_main

    # 4. CWE-476 NULL Pointer Dereference: drive pointer across 2 harness calls (valid non-null on call 1, NULL on call 2)
    # and omit unguessable English error message in reference else branch.
    if cwe == "CWE-476":
        ptr_specs: dict[str, tuple[str, str]] = {
            "char": (
                "extern char *g_opt_ptr;\n",
                'char *g_opt_ptr = NULL;\nint main(void) {\n    char sample_buf[] = "valid_payload";\n    g_opt_ptr = sample_buf;\n    process_item();\n    g_opt_ptr = NULL;\n    process_item();\n    return 0;\n}\n',
            ),
            "int": (
                "extern int *g_opt_ptr;\n",
                "int *g_opt_ptr = NULL;\nint main(void) {\n    int sample_val = 42;\n    g_opt_ptr = &sample_val;\n    process_item();\n    g_opt_ptr = NULL;\n    process_item();\n    return 0;\n}\n",
            ),
            "int64_t": (
                "extern int64_t *g_opt_ptr;\n",
                "int64_t *g_opt_ptr = NULL;\nint main(void) {\n    int64_t sample_val = 42LL;\n    g_opt_ptr = &sample_val;\n    process_item();\n    g_opt_ptr = NULL;\n    process_item();\n    return 0;\n}\n",
            ),
            "long": (
                "extern long *g_opt_ptr;\n",
                "long *g_opt_ptr = NULL;\nint main(void) {\n    long sample_val = 42L;\n    g_opt_ptr = &sample_val;\n    process_item();\n    g_opt_ptr = NULL;\n    process_item();\n    return 0;\n}\n",
            ),
            "struct": (
                "extern IntPair *g_opt_ptr;\n",
                "IntPair *g_opt_ptr = NULL;\nint main(void) {\n    IntPair sample_val = {7, 9};\n    g_opt_ptr = &sample_val;\n    process_item();\n    g_opt_ptr = NULL;\n    process_item();\n    return 0;\n}\n",
            ),
        }
        if base_pattern in ptr_specs:
            extra_decl, harness_main = ptr_specs[base_pattern]
            new_buggy = [re.sub(r"\bdata\s*=\s*NULL\s*;", "data = g_opt_ptr;", it) for it in buggy_items]
            new_ref = [
                re.sub(
                    r"\belse\s*\{\s*printLine\s*\(\s*\"data is NULL\"\s*\)\s*;\s*\}",
                    "",
                    re.sub(r"\bdata\s*=\s*NULL\s*;", "data = g_opt_ptr;", it),
                )
                for it in ref_items
            ]
            return new_buggy, new_ref, extra_decl, harness_main

        if base_pattern == "binary_if":
            extra_decl = "extern IntPair *g_opt_ptr;\n"
            harness_main = (
                "IntPair *g_opt_ptr = NULL;\n"
                "int main(void) {\n"
                "    IntPair sample_val = {5, 9};\n"
                "    g_opt_ptr = &sample_val;\n"
                "    process_item();\n"
                "    g_opt_ptr = NULL;\n"
                "    process_item();\n"
                "    return 0;\n"
                "}\n"
            )
            new_buggy = [
                re.sub(
                    r"\btwoIntsStructPointer\s*=\s*NULL\s*;",
                    "twoIntsStructPointer = g_opt_ptr;",
                    it,
                )
                for it in buggy_items
            ]
            new_ref = [
                re.sub(
                    r"\btwoIntsStructPointer\s*=\s*NULL\s*;",
                    "twoIntsStructPointer = g_opt_ptr;",
                    it,
                )
                for it in ref_items
            ]
            return new_buggy, new_ref, extra_decl, harness_main

        if base_pattern == "deref_after_check":
            extra_decl = "extern int *g_opt_ptr;\n"
            harness_main = (
                "int *g_opt_ptr = NULL;\n"
                "int main(void) {\n"
                "    int sample_val = 42;\n"
                "    g_opt_ptr = &sample_val;\n"
                "    process_item();\n"
                "    g_opt_ptr = NULL;\n"
                "    process_item();\n"
                "    return 0;\n"
                "}\n"
            )
            new_buggy = [
                re.sub(r"\bintPointer\s*=\s*NULL\s*;", "intPointer = g_opt_ptr;", it)
                for it in buggy_items
            ]
            new_ref = [
                re.sub(
                    r'if\s*\(\s*intPointer\s*==\s*NULL\s*\)\s*\{\s*printLine\s*\(\s*"pointer is NULL"\s*\)\s*;\s*\}',
                    "if (intPointer != NULL) { printIntLine(*intPointer); }",
                    re.sub(r"\bintPointer\s*=\s*NULL\s*;", "intPointer = g_opt_ptr;", it),
                )
                for it in ref_items
            ]
            return new_buggy, new_ref, extra_decl, harness_main

    # 5. Array index bounds tasks (CWE129_large / CWE839_negative): align existing else error message
    # between buggy_code and reference_patch_code so there is no unguessable wording change.
    if "CWE129_large" in base_pattern or "CWE839_negative" in base_pattern:
        err_norm_re = re.compile(
            r'printLine\s*\(\s*"ERROR: Array index is (?:negative\.?|too big\.?)"\s*\)'
        )
        new_buggy = [
            err_norm_re.sub('printLine("ERROR: Array index is out-of-bounds")', it)
            for it in buggy_items
        ]
        return new_buggy, ref_items, "", default_main

    return buggy_items, ref_items, "", default_main


def _sanitize_code_body(code: str, is_buggy: bool, chosen_good: str) -> str:
    """Rename all Juliet / CWE / bad / good / sink identifiers and string literals to neutral names."""
    # Sanitize string literals containing forbidden words
    code = code.replace('"Benign, fixed string"', '"unreachable branch"')
    code = code.replace('"BadSink"', '"sample_input"')
    code = code.replace('"GoodSink"', '"sample_input"')

    # Apply standard Juliet I/O and struct renames
    for pattern, repl in IO_RENAMES:
        code = pattern.sub(repl, code)

    if is_buggy:
        # Normalize non-static _41 badSink to static void handle_data so linkage matches reference
        code = re.sub(
            r"\b(?:static\s+)?void\s+(?:CWE\w+_)?badSink\b",
            "static void handle_data",
            code,
        )
        code = re.sub(r"\b(?:CWE\w+_)?badSink\b", "handle_data", code)
        code = re.sub(r"\b(?:CWE\w+_)?badSource\b", "acquire_data", code)
        code = re.sub(r"\bhelperBad\b", "helper_a", code)
        code = re.sub(r"\bbadStatic\b", "g_flag", code)
        code = re.sub(r"\bCWE\w+_badData\b", "g_item_slot", code)
        code = re.sub(
            r"\bvoid\s+CWE\w+_bad\s*\(\s*(?:void)?\s*\)",
            "void process_item(void)",
            code,
        )
    else:
        cg = re.escape(chosen_good)
        code = re.sub(
            rf"\b(?:static\s+)?void\s+(?:CWE\w+_)?{cg}Sink\b",
            "static void handle_data",
            code,
        )
        code = re.sub(rf"\b(?:CWE\w+_)?{cg}Sink\b", "handle_data", code)
        code = re.sub(rf"\b(?:CWE\w+_)?{cg}Source\b", "acquire_data", code)
        code = re.sub(r"\bhelperGood\b", "helper_a", code)
        code = re.sub(rf"\b{cg}Static\b", "g_flag", code)
        code = re.sub(rf"\bCWE\w+_{cg}Data\b", "g_item_slot", code)
        code = re.sub(
            rf"\b(?:static\s+)?void\s+{cg}\s*\(\s*(?:void)?\s*\)",
            "void process_item(void)",
            code,
        )

    # Rename `goto sink; sink:` label in _18 flow variants
    code = re.sub(r"\bsink\b", "apply_stage", code)
    return code


def sanitize_juliet_file(filepath: str | Path, cwe: str) -> SanitizedCandidate | None:
    """Parse, extract, sanitize, and clang-format a single-file Juliet C testcase."""
    path = Path(filepath)
    fname = path.name
    m_flow = re.search(r"_(\d+)\.c$", fname)
    if not m_flow:
        return None
    flow_variant = m_flow.group(1)

    low_name = fname.lower()
    if any(tok in low_name for tok in SKIP_FILENAME_TOKENS):
        return None

    raw = path.read_text(encoding="utf-8", errors="replace")

    # Strip `#ifdef INCLUDEMAIN ...` tail first so `srand`/`main` in Juliet's test wrapper don't interfere
    inc_main_idx = raw.find("#ifdef INCLUDEMAIN")
    if inc_main_idx != -1:
        raw = raw[:inc_main_idx]

    no_comments = strip_c_comments(raw)
    if any(tok in no_comments for tok in SKIP_BODY_TOKENS):
        return None
    if re.search(r"\b(?:rand|srand)\s*\(", no_comments):
        return None

    norm = _normalize_platform_directives(no_comments)

    m_bad = re.search(
        r"#\s*ifndef\s+OMITBAD\b(.*?)#\s*endif\b",
        norm,
        flags=re.DOTALL,
    )
    m_good = re.search(
        r"#\s*ifndef\s+OMITGOOD\b(.*?)#\s*endif\b",
        norm,
        flags=re.DOTALL,
    )
    if not m_bad or not m_good:
        return None

    preamble_raw = norm[: m_bad.start()]
    bad_raw = m_bad.group(1)
    good_raw = m_good.group(1)

    pre_items = _split_top_level_items(preamble_raw)
    bad_items = _split_top_level_items(bad_raw)
    good_items = _split_top_level_items(good_raw)

    chosen_good = _choose_good_variant(good_items, cwe=cwe)
    if chosen_good is None:
        return None

    filtered_good = _filter_good_items(good_items, chosen_good=chosen_good)
    pre_buggy = _filter_preamble_items(pre_items, is_buggy=True, chosen_good=chosen_good)
    pre_ref = _filter_preamble_items(pre_items, is_buggy=False, chosen_good=chosen_good)

    buggy_all = _replace_malloc_exit_guards(pre_buggy + bad_items)
    ref_all = _replace_malloc_exit_guards(pre_ref + filtered_good)

    template_group = compute_template_group(path, cwe=cwe)
    base_pattern = template_group[len(cwe) + 1 :]

    adapted = _apply_domain_adaptations(
        cwe=cwe,
        base_pattern=base_pattern,
        buggy_items=buggy_all,
        ref_items=ref_all,
    )
    if adapted is None:
        return None
    buggy_all, ref_all, extra_module_decls, harness_main = adapted

    buggy_body = _sanitize_code_body("\n\n".join(buggy_all), is_buggy=True, chosen_good=chosen_good)
    ref_body = _sanitize_code_body("\n\n".join(ref_all), is_buggy=False, chosen_good=chosen_good)

    if "void process_item(void)" not in buggy_body or "void process_item(void)" not in ref_body:
        return None

    header = MODULE_PREAMBLE_BASE + (f"\n{extra_module_decls}" if extra_module_decls else "")
    buggy_full = f"{header}\n{buggy_body}\n"
    ref_full = f"{header}\n{ref_body}\n"
    harness_full = f"{HARNESS_COMMON}\n{harness_main}"

    # Verify zero comments and zero forbidden substrings before invoking clang-format
    if find_forbidden_substrings(buggy_full) or find_forbidden_substrings(ref_full):
        return None
    if check_static_guard(buggy_full) is not None or check_static_guard(ref_full) is not None:
        return None

    try:
        buggy_fmt = clang_format_code(buggy_full)
        ref_fmt = clang_format_code(ref_full)
        harness_fmt = clang_format_code(harness_full)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return None

    # Final post-format checks
    if find_forbidden_substrings(buggy_fmt) or find_forbidden_substrings(ref_fmt):
        return None
    if check_static_guard(buggy_fmt) is not None or check_static_guard(ref_fmt) is not None:
        return None

    return SanitizedCandidate(
        source_path=str(path),
        cwe=cwe,
        template_group=template_group,
        flow_variant=flow_variant,
        chosen_good_name=chosen_good,
        buggy_code=buggy_fmt,
        reference_patch_code=ref_fmt,
        test_harness=harness_fmt,
        entry_signature=ENTRY_SIGNATURE,
    )


def sanitize_asan_report(
    raw_stderr: str,
    workdir: str | Path | None = None,
    max_chars: int = 2500,
) -> str:
    """Normalize paths in ASan/UBSan/LSan stderr to `module.c` / `harness.c` and truncate cleanly."""
    text = raw_stderr.replace("\r\n", "\n")

    if workdir is not None:
        wd_str = str(workdir).rstrip("/")
        real_str = os.path.realpath(wd_str).rstrip("/")
        for prefix in sorted({wd_str, real_str}, key=len, reverse=True):
            if prefix:
                text = text.replace(prefix + "/", "")
                text = text.replace(prefix, ".")

    # Strip any remaining absolute paths pointing to module.c, harness.c, or runner*
    text = re.sub(r"(?:/[\w.\-]+)+/(module\.c|harness\.c|runner\w*)", r"\1", text)
    # Strip PID numbers in ==12345== so reports are clean and deterministic
    text = re.sub(r"==\d+==", "==PID==", text)
    # Scrub accidental hex-digit 'bad' inside ASLR pointer literals (e.g. 0x7ffc4bad8120 -> 0x7ffc4b0d8120)
    hex_bad_re = re.compile(r"(0x[0-9a-fA-F]*?)bad([0-9a-fA-F]*)", re.IGNORECASE)
    while hex_bad_re.search(text):
        text = hex_bad_re.sub(r"\1b0d\2", text)

    lines = [ln.rstrip() for ln in text.splitlines()]

    # Extract SUMMARY line if present so truncation always keeps it
    summary_lines = [ln for ln in lines if ln.lstrip().startswith("SUMMARY:")]

    # Drop verbose shadow-byte table first if report exceeds max_chars
    joined = "\n".join(lines).strip()
    if len(joined) > max_chars:
        filtered: list[str] = []
        in_shadow = False
        for ln in lines:
            if ln.startswith("Shadow bytes around the buggy address:"):
                in_shadow = True
                continue
            if in_shadow:
                if ln.startswith("Shadow byte legend:") or ln.lstrip().startswith("SUMMARY:") or ln.startswith("=="):
                    if ln.lstrip().startswith("SUMMARY:") or (ln.startswith("==") and "ABORTING" in ln):
                        in_shadow = False
                        filtered.append(ln)
                    continue
                continue
            filtered.append(ln)
        lines = filtered
        joined = "\n".join(lines).strip()

    if len(joined) > max_chars:
        summary_tail = ("\n...\n" + summary_lines[-1]) if summary_lines else "\n..."
        budget = max(200, max_chars - len(summary_tail))
        kept: list[str] = []
        used = 0
        for ln in lines:
            if summary_lines and ln == summary_lines[-1]:
                continue
            add_len = len(ln) + (1 if kept else 0)
            if used + add_len > budget:
                break
            kept.append(ln)
            used += add_len
        joined = "\n".join(kept).rstrip() + summary_tail

    return joined.strip()
