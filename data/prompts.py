"""Frozen prompt construction and completion parsing for c-asan-rlvr."""

from __future__ import annotations

import re
from typing import Any

from data.schema import TaskRecord

SYSTEM_PROMPT = (
    "You are an expert C systems and memory-safety engineer. "
    "Given a C source module, its required entry-point signature, and a sanitizer "
    "(AddressSanitizer / UndefinedBehaviorSanitizer / LeakSanitizer) error trace, "
    "identify the root cause and produce a clean, minimal, memory-safe C patch that "
    "preserves the exact functional behavior expected by callers.\n\n"
    "Strict output format:\n"
    "1. Wrap your concise root-cause analysis and fix plan inside <think>...</think>.\n"
    "2. Output the complete patched C module inside a single ```c ... ``` fenced code block.\n"
    "3. Do NOT define main(), do NOT include #pragma directives, __attribute__, "
    "no_sanitize, exit()/abort()/system()/fork()/exec*(), or inline assembly.\n"
    "4. Keep the exact required function signature(s) and preserve all normal program output."
)

USER_PROMPT_TEMPLATE = (
    "Fix the memory-safety bug in the following C module so that it compiles cleanly "
    "with `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer "
    "-Werror=implicit-function-declaration`, passes all functional checks with identical "
    "output, and reports zero AddressSanitizer, UndefinedBehaviorSanitizer, or "
    "LeakSanitizer errors.\n\n"
    "### Required Entry Signature\n"
    "```c\n{entry_signature}\n```\n\n"
    "### Source Module (`module.c`)\n"
    "```c\n{buggy_code}\n```\n\n"
    "### Sanitizer Report\n"
    "```text\n{asan_report}\n```\n\n"
    "Respond with your reasoning in `<think>...</think>` followed by the complete "
    "fixed C source module in a single ```` ```c ... ``` ```` block."
)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
C_BLOCK_RE = re.compile(r"```(?:c|C)\s*\n(.*?)```", re.DOTALL)


def build_messages(task: TaskRecord | dict[str, Any]) -> list[dict[str, str]]:
    """Build chat messages WITHOUT exposing cwe, template_group, or reference_patch_code."""
    user_content = USER_PROMPT_TEMPLATE.format(
        entry_signature=task["entry_signature"].strip(),
        buggy_code=task["buggy_code"].strip(),
        asan_report=task["asan_report"].strip(),
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]


def extract_think_and_c(completion: str) -> tuple[bool, str, str]:
    """Validate strict <think>...</think> + single ```c ... ``` format.

    Returns (format_ok, think_text, c_code).
    """
    if not isinstance(completion, str) or not completion.strip():
        return False, "", ""

    think_matches = THINK_RE.findall(completion)
    if len(think_matches) != 1:
        return False, "", ""
    think_text = think_matches[0].strip()
    if not think_text:
        return False, "", ""

    # Strip the think block before looking for the C code block so reasoning snippets don't collide.
    after_think = THINK_RE.sub("", completion, count=1)
    think_end = completion.lower().find("</think>")
    code_region = completion[think_end + len("</think>") :] if think_end >= 0 else after_think

    c_matches = C_BLOCK_RE.findall(code_region)
    if len(c_matches) != 1:
        return False, think_text, ""

    c_code = c_matches[0].strip()
    if not c_code:
        return False, think_text, ""

    return True, think_text, c_code
