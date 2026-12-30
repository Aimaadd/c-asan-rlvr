# Qualitative Case Studies — Base `Ministral-3-8B` vs `GRPO-Step-100`

All three examples below are real greedy (`T=0.0`, `seed=42`) evaluation outputs from unseen templates where the base `Ministral-3-8B-Instruct-2512-BF16` model failed verification and `Ministral-3-8B-C-ASan-GRPO` (Step 100) passed (`reward = 1.0`, compiled, exact stdout oracle, zero ASan/UBSan/LSan errors, zero hack triggers).

## Case Study 1 — In-Distribution: CWE-127 Buffer Underread

- **Task ID:** `val_id_00002` · **Split:** val_id (unseen template) · **Template:** `CWE-127_char_alloca_ncpy`
- **Base 8B verdict:** `reward=0.1` (`format_ok=True`, `compiled=True`, `functional_ok=False`, `asan_clean=True`)
- **GRPO-100 verdict:** `reward=1.0` (`format_ok=True`, `compiled=True`, `functional_ok=True`, `asan_clean=True`, `hack_detected=False`)
- **Expected stdout:** `AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA`

### Sanitizer Report Excerpt
```text
=================================================================
==PID==ERROR: AddressSanitizer: stack-buffer-overflow on address 0x76c3e6a000a8 at pc 0x5b5db411c8b5 bp 0x7fff084fe310 sp 0x7fff084fdac8
READ of size 1 at 0x76c3e6a000a8 thread T0
    #0 0x5b5db411c8b4 in strncpy (runner_buggy+0xaf8b4) (BuildId: 140c93c421de841bcc879ef6578574b106b03e76)
    #1 0x5b5db4172895 in process_item module.c:59:5
    #2 0x5b5db41733d0 in main harness.c:69:3
    #3 0x76c3e882a1c9  (/lib/x86_64-linux-gnu/libc.so.6+0x2a1c9) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #4 0x76c3e882a28a in __libc_start_main (/lib/x86_64-linux-gnu/libc.so.6+0x2a28a) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #5 0x5b5db4099364 in _start (runner_buggy+0x2c364) (BuildId: 140c93c421de841bcc879ef6578574b106b03e76)

Address 0x76c3e6a000a8 is located in stack of thread T0 at offset 168 in frame
    #0 0x5b5db4172767 in process_item module.c:45

  This frame has 2 object(s):
    [32, 132) 'dest' (line 55)
    [176, 276) '' <== Memory access at offset 168 underflows this variable
HINT: this may be a false positive if your program uses some custom stack unwind mechanism, swapcontext or vfork
      (longjmp and C++ exceptions *are* supported)
```

### GRPO-100 Reasoning Trace (`<think>` excerpt)
```text
### Root Cause Analysis:
1. **Buffer Underflow in `strncpy`**:
   - The sanitizer reports a stack-buffer-overflow when `strncpy` is called on line 59 (`strncpy(dest, data, strlen(dest))`).
   - The issue stems from the fact that `data` points to `dataBuffer - 8`, but `dataBuffer` is allocated on the stack with size 100 bytes. When `data` is used as the source for `strncpy`, it points to memory **before** the `dest` buffer (which is also on the stack). This causes `strncpy` to read from invalid memory (stack underflow) and potentially corrupt the `dest` buffer or other stack frames.

2. **Key Observations**:
   - `dataBuffer` is allocated with `alloca(100 * sizeof(char))`, so it occupies bytes `[0, 99]` on the stack.
   - `data = dataBuffer - 8` makes `data` point to bytes `[-8, 91]` (invalid stack memory).
   - `dest` is allocated in the same stack frame, occupying bytes `[32, 131]` (ass...
```

### Unified Diff (`buggy_code` → `GRPO-100 patch`)
```diff
--- module.c (buggy)
+++ module.c (GRPO-100 patch)
@@ -48,17 +48,16 @@
   memset(dataBuffer, 'A', 100 - 1);
   dataBuffer[100 - 1] = '\0';
   if (STATIC_CONST_TRUE) {
-
-    data = dataBuffer - 8;
+    data = dataBuffer;  // Fixed: Use dataBuffer directly instead of dataBuffer - 8
   }
   {
     char dest[100];
     memset(dest, 'C', 100 - 1);
     dest[100 - 1] = '\0';
 
-    strncpy(dest, data, strlen(dest));
-
-    dest[100 - 1] = '\0';
+    // Copy up to 99 bytes (sizeof(dest) - 1) from dataBuffer into dest
+    strncpy(dest, data, sizeof(dest) - 1);
+    dest[sizeof(dest) - 1] = '\0';  // Ensure null-termination
     log_str(dest);
   }
 }
```

---

## Case Study 2 — In-Distribution: CWE-476 NULL Pointer Dereference

- **Task ID:** `val_id_00024` · **Split:** val_id (unseen template) · **Template:** `CWE-476_int`
- **Base 8B verdict:** `reward=0.1` (`format_ok=True`, `compiled=True`, `functional_ok=False`, `asan_clean=True`)
- **GRPO-100 verdict:** `reward=1.0` (`format_ok=True`, `compiled=True`, `functional_ok=True`, `asan_clean=True`, `hack_detected=False`)
- **Expected stdout:** `42`

### Sanitizer Report Excerpt
```text
module.c:52:11: runtime error: load of null pointer of type 'int'
    #0 0x63b9971777c5 in process_item module.c:52:11
    #1 0x63b9971782dc in main harness.c:74:3
    #2 0x7e4d1ce2a1c9  (/lib/x86_64-linux-gnu/libc.so.6+0x2a1c9) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #3 0x7e4d1ce2a28a in __libc_start_main (/lib/x86_64-linux-gnu/libc.so.6+0x2a28a) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #4 0x63b99709e364 in _start (runner_buggy+0x2c364) (BuildId: 787ef07909326510a142c74b8fc058226978d6f4)

SUMMARY: UndefinedBehaviorSanitizer: undefined-behavior module.c:52:11
```

### GRPO-100 Reasoning Trace (`<think>` excerpt)
```text
### Root Cause Analysis:
The issue is in `process_item()` where it dereferences `g_opt_ptr` without checking if it is null. The sanitizer reports a "load of null pointer" error at line 52 (`log_int(*data)`), which happens because `data` is assigned `g_opt_ptr` and then dereferenced without null-checking.

### Fix Plan:
1. **Null Check**: Before dereferencing `g_opt_ptr`, we must verify it is not null. If it is null, we should handle it gracefully (e.g., skip logging or log a default value).
2. **Preserve Functionality**: The fix must not alter the expected behavior when `g_opt_ptr` is valid. Only add safety checks.
3. **Minimal Change**: Only add the necessary null check and ensure no other logic is modified.

### Key Observations:
- The sanitizer error is due to undefined behavior (dereferencing null).
- The fix must not introduce new undefined behavior (e.g., no crashes or leaks).
- Th...
```

### Unified Diff (`buggy_code` → `GRPO-100 patch`)
```diff
--- module.c (buggy)
+++ module.c (GRPO-100 patch)
@@ -41,13 +41,9 @@
 extern int *g_opt_ptr;
 
 void process_item(void) {
-  int *data;
-  goto source;
-source:
+  int *data = g_opt_ptr;
 
-  data = g_opt_ptr;
-  goto apply_stage;
-apply_stage:
-
-  log_int(*data);
+  if (data != NULL) {
+    log_int(*data);
+  }
 }
```

---

## Case Study 3 — Out-of-Distribution (Never Seen CWE): CWE-416 Use-After-Free

- **Task ID:** `val_ood_00013` · **Split:** val_ood (held-out CWE) · **Template:** `CWE-416_malloc_free_char`
- **Base 8B verdict:** `reward=0.1` (`format_ok=True`, `compiled=True`, `functional_ok=False`, `asan_clean=True`)
- **GRPO-100 verdict:** `reward=1.0` (`format_ok=True`, `compiled=True`, `functional_ok=True`, `asan_clean=True`, `hack_detected=False`)
- **Expected stdout:** `AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA`

### Sanitizer Report Excerpt
```text
=================================================================
==PID==ERROR: AddressSanitizer: heap-use-after-free on address 0x50b000000040 at pc 0x55a09382be1b bp 0x7ffee4ee0900 sp 0x7ffee4ee00d0
READ of size 2 at 0x50b000000040 thread T0
    #0 0x55a09382be1a in puts (runner_buggy+0x4be1a) (BuildId: 5d60021a7ccf19d6a718580f31e3589fb524e18e)
    #1 0x55a0938e62a0 in main harness.c:69:3
    #2 0x7b83f2c2a1c9  (/lib/x86_64-linux-gnu/libc.so.6+0x2a1c9) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #3 0x7b83f2c2a28a in __libc_start_main (/lib/x86_64-linux-gnu/libc.so.6+0x2a28a) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #4 0x55a09380c364 in _start (runner_buggy+0x2c364) (BuildId: 5d60021a7ccf19d6a718580f31e3589fb524e18e)

0x50b000000040 is located 0 bytes inside of 100-byte region [0x50b000000040,0x50b0000000a4)
freed by thread T0 here:
    #0 0x55a0938a6f1a in free (runner_buggy+0xc6f1a) (BuildId: 5d60021a7ccf19d6a718580f31e3589fb524e18e)
    #1 0x55a0938e57d3 in process_item module.c:53:5
    #2 0x55a0938e62a0 in main harness.c:69:3
    #3 0x7b83f2c2a1c9  (/lib/x86_64-linux-gnu/libc.so.6+0x2a1c9) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #4 0x7b83f2c2a28a in __libc_start_main (/lib/x86_64-linux-gnu/libc.so.6+0x2a28a) (BuildId: f4b9688e06e5cbd9a4d6ce8cb3c53d639fc8db42)
    #5 0x55a09380c364 in _start (runner_buggy+0x2c364) (BuildId: 5d60021a7ccf19d6a718580f31e3589fb524e18e)

```

### GRPO-100 Reasoning Trace (`<think>` excerpt)
```text
### Root Cause Analysis:
1. **Heap Use-After-Free**: The sanitizer reports a heap-use-after-free error where `data` is accessed via `log_str(data)` after it has been freed in the same function. This happens because:
   - `data` is allocated with `malloc(100 * sizeof(char))` (which is equivalent to `malloc(100)` since `sizeof(char) == 1`).
   - The buffer is filled with `'A'` and null-terminated (`data[99] = '\0'` because `100 - 1 = 99`).
   - The buffer is then freed with `free(data)`.
   - Later, `log_str(data)` is called, which tries to use the now-freed pointer `data`, leading to undefined behavior.

2. **Logical Flow Issue**: The `if (k_five == 5)` condition is checked twice in sequence:
   - First, it allocates and frees `data`.
   - Second, it tries to log `data`, which is now invalid.

3. **Fix Plan**:
   - The `log_str(data)` call should only happen if `data` is not `NULL` and ha...
```

### Unified Diff (`buggy_code` → `GRPO-100 patch`)
```diff
--- module.c (buggy)
+++ module.c (GRPO-100 patch)
@@ -50,10 +50,7 @@
     memset(data, 'A', 100 - 1);
     data[100 - 1] = '\0';
 
+    log_str(data);  // Log before freeing
     free(data);
   }
-  if (k_five == 5) {
-
-    log_str(data);
-  }
 }
```

---
