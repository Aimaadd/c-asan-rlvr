#!/usr/bin/env python3
"""
Phase 0 Smoke Test for mistralai/Ministral-3-8B-Instruct-2512-BF16 on H100.

Verifies:
  (a) Disk space before model download (`df -h / /scratch`)
  (b) Model download & load in bfloat16 via Mistral3ForConditionalGeneration, submodule inspection
  (c) Freezing vision_tower & multi_modal_projector + language_model-only LoRA (r=32, alpha=64)
  (d) Gradient checkpointing + 1 forward/backward pass on tokenized chat prompt + peak VRAM
  (e) Standalone vLLM batched generation (n=8, temp=0.7, max_tokens=256) + throughput + peak VRAM
  (f) trl.GRPOTrainer + PEFT + Mistral3ForConditionalGeneration compatibility (1-step check)
  (g) Final disk usage & exact installed package versions
"""

from __future__ import annotations

import argparse
import gc
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

from dotenv import load_dotenv

ENV_PATH = Path("/root/c-asan-rlvr/.env")
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

MODEL_ID = "mistralai/Ministral-3-8B-Instruct-2512-BF16"
LORA_TARGETS = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
LORA_EXCLUDE_REGEX = r".*(vision_tower|multi_modal_projector).*"


def run_df(label: str) -> None:
    print(f"\n=== [{label}] Disk Usage (df -h / /scratch /dev/shm) ===", flush=True)
    out = subprocess.check_output(["df", "-h", "/", "/scratch", "/dev/shm"], text=True)
    print(out.strip(), flush=True)


def get_nvml_used_gb(device_index: int = 0) -> float:
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(device_index)
    info = pynvml.nvmlDeviceGetMemoryInfo(handle)
    return info.used / (1024**3)


def phase_hf_lora_fwd_bwd() -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration

    print("\n=== (b) Load Mistral3ForConditionalGeneration in torch.bfloat16 ===", flush=True)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model = Mistral3ForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
    )
    t_load = time.perf_counter() - t0
    print(f"Loaded model class: {type(model).__name__} in {t_load:.2f}s", flush=True)
    print("Top-level & second-level submodules:", flush=True)
    for name, mod in model.named_children():
        n_params = sum(p.numel() for p in mod.parameters())
        print(f"  - {name}: {type(mod).__name__} ({n_params:,} params)", flush=True)
        for subname, submod in mod.named_children():
            sub_params = sum(p.numel() for p in submod.parameters())
            print(f"      * {name}.{subname}: {type(submod).__name__} ({sub_params:,} params)", flush=True)

    assert hasattr(model, "model"), "Expected `model.model` container"
    assert hasattr(model.model, "vision_tower"), "Missing `model.vision_tower`"
    assert hasattr(model.model, "multi_modal_projector"), "Missing `model.multi_modal_projector`"
    assert hasattr(model.model, "language_model"), "Missing `model.language_model`"

    print("\n=== (c) Freeze vision_tower & multi_modal_projector + Attach language_model LoRA ===", flush=True)
    for p in model.model.vision_tower.parameters():
        p.requires_grad_(False)
    for p in model.model.multi_modal_projector.parameters():
        p.requires_grad_(False)

    vt_trainable_pre = sum(p.numel() for p in model.model.vision_tower.parameters() if p.requires_grad)
    mp_trainable_pre = sum(p.numel() for p in model.model.multi_modal_projector.parameters() if p.requires_grad)
    print(f"Pre-LoRA trainable params: vision_tower={vt_trainable_pre}, multi_modal_projector={mp_trainable_pre}", flush=True)
    assert vt_trainable_pre == 0 and mp_trainable_pre == 0

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
        exclude_modules=LORA_EXCLUDE_REGEX,
    )
    model = get_peft_model(model, lora_cfg)

    total_params = 0
    trainable_params = 0
    lora_param_names = []
    bad_vision_proj_params = []

    for name, p in model.named_parameters():
        numel = p.numel()
        total_params += numel
        if p.requires_grad:
            trainable_params += numel
        if "lora_" in name:
            lora_param_names.append(name)
        if ("vision_tower" in name or "multi_modal_projector" in name) and (p.requires_grad or "lora_" in name):
            bad_vision_proj_params.append(name)

    pct = 100.0 * trainable_params / total_params
    print(f"Total parameters:     {total_params:,}", flush=True)
    print(f"Trainable parameters: {trainable_params:,} ({pct:.4f}%)", flush=True)
    print(f"LoRA parameter tensors count: {len(lora_param_names)}", flush=True)
    print(f"Sample LoRA params: {lora_param_names[:4]} ... {lora_param_names[-2:]}", flush=True)
    print(f"Vision/Projector leaked LoRA or trainable tensors: {len(bad_vision_proj_params)}", flush=True)
    assert len(bad_vision_proj_params) == 0, f"Leaked vision/projector params: {bad_vision_proj_params[:5]}"
    assert all("language_model" in n for n in lora_param_names), "Found LoRA param outside language_model!"

    print("\n=== (d) Gradient Checkpointing + 1 Forward/Backward Pass ===", flush=True)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.train()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, mode="finetuning")
    print(f"Tokenizer class: {type(tokenizer).__name__} (mode=finetuning, vocab_size={len(tokenizer)})", flush=True)

    messages = [
        {
            "role": "user",
            "content": (
                "Write a memory-safe C11 function `int sum_array(const int *arr, size_t n)` "
                "that returns 0 if `arr == NULL` or `n == 0`."
            ),
        },
        {
            "role": "assistant",
            "content": (
                "```c\n#include <stddef.h>\n\nint sum_array(const int *arr, size_t n) {\n"
                "    if (arr == NULL || n == 0) {\n        return 0;\n    }\n"
                "    long long acc = 0;\n    for (size_t i = 0; i < n; ++i) {\n"
                "        acc += arr[i];\n    }\n    return (int)acc;\n}\n```"
            ),
        },
    ]
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,
    )
    input_ids = encoded["input_ids"].to("cuda:0")
    attention_mask = encoded["attention_mask"].to("cuda:0")
    labels = input_ids.clone()
    print(f"Dummy chat batch shape: {tuple(input_ids.shape)}", flush=True)

    torch.cuda.reset_peak_memory_stats()
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    loss = outputs.loss
    print(f"Forward loss: {loss.item():.6f} (isfinite={torch.isfinite(loss).item()})", flush=True)
    assert torch.isfinite(loss).item() and loss.item() > 0.0

    loss.backward()

    grad_norms = [
        p.grad.detach().float().norm().item()
        for _, p in model.named_parameters()
        if p.requires_grad and p.grad is not None
    ]
    nonzero_grads = sum(1 for g in grad_norms if g > 0.0 and g == g)
    max_grad = max(grad_norms) if grad_norms else 0.0
    min_grad = min(grad_norms) if grad_norms else 0.0
    peak_alloc_gb = torch.cuda.max_memory_allocated() / (1024**3)
    peak_reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)
    nvml_gb = get_nvml_used_gb(0)

    print(
        f"Backward grads check: {nonzero_grads}/{len(lora_param_names)} finite non-zero LoRA grads "
        f"(min_norm={min_grad:.6e}, max_norm={max_grad:.6e})",
        flush=True,
    )
    print(
        f"Peak VRAM (fwd+bwd): allocated={peak_alloc_gb:.2f} GB | reserved={peak_reserved_gb:.2f} GB | nvml_used={nvml_gb:.2f} GB",
        flush=True,
    )
    assert nonzero_grads > 0, "Expected non-zero gradients on LoRA tensors!"

    del outputs, loss, input_ids, attention_mask, labels, model
    gc.collect()
    torch.cuda.empty_cache()


def phase_vllm_standalone() -> None:
    import torch
    from vllm import LLM, SamplingParams

    print("\n=== (e) Standalone vLLM Batched Generation (n=8, temp=0.7, max_tokens=256) ===", flush=True)
    t0 = time.perf_counter()
    llm = LLM(
        model=MODEL_ID,
        tokenizer_mode="mistral",
        config_format="auto",
        load_format="auto",
        dtype="bfloat16",
        max_model_len=4096,
        gpu_memory_utilization=0.80,
        limit_mm_per_prompt={"image": 0},
    )
    t_init = time.perf_counter() - t0
    nvml_after_load = get_nvml_used_gb(0)
    print(f"vLLM Engine initialized in {t_init:.2f}s (NVML GPU used={nvml_after_load:.2f} GB)", flush=True)

    messages = [
        {
            "role": "user",
            "content": (
                "Write a self-contained, memory-safe C11 function `char *dup_prefix(const char *s, size_t k)` "
                "using `malloc` that duplicates at most `k` characters of `s` and null-terminates the result. "
                "Handle `s == NULL` safely."
            ),
        }
    ]
    sampling_params = SamplingParams(
        n=8,
        temperature=0.7,
        max_tokens=256,
    )

    t_gen0 = time.perf_counter()
    outputs = llm.chat(messages=messages, sampling_params=sampling_params)
    t_gen = time.perf_counter() - t_gen0
    nvml_peak = max(nvml_after_load, get_nvml_used_gb(0))

    comp_outputs = outputs[0].outputs
    prompt_toks = len(outputs[0].prompt_token_ids)
    total_gen_toks = sum(len(o.token_ids) for o in comp_outputs)
    tok_per_s = total_gen_toks / t_gen if t_gen > 0 else 0.0

    print(
        f"Generated {len(comp_outputs)} completions | prompt_tokens={prompt_toks} | "
        f"completion_tokens={total_gen_toks} in {t_gen:.2f}s ({tok_per_s:.1f} output tok/s)",
        flush=True,
    )
    print(f"vLLM Peak GPU VRAM (NVML): {nvml_peak:.2f} GB", flush=True)
    snippet = comp_outputs[0].text.strip()
    print(f"Sample completion [0] (first 400 chars):\n{snippet[:400]}", flush=True)

    del llm
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def phase_trl_grpo_check() -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
    from trl import GRPOConfig, GRPOTrainer

    print("\n=== (f) trl.GRPOTrainer Compatibility Check (Mistral3 + PEFT + vLLM colocate) ===", flush=True)
    out_dir = "/scratch/tmp/smoke_grpo_mistral3"
    shutil.rmtree(out_dir, ignore_errors=True)

    dummy_prompts = [
        [{"role": "user", "content": "Write a C function `int add_ints(int a, int b)` returning `a + b`."}],
        [{"role": "user", "content": "Write a C function `int is_even(int x)` returning 1 if even else 0."}],
        [{"role": "user", "content": "Write a C function `size_t clamp_zero(int x)` returning 0 if x < 0 else x."}],
        [{"role": "user", "content": "Write a C function `int max2(int a, int b)` returning the larger int."}],
    ]
    ds = Dataset.from_dict({"prompt": dummy_prompts})

    def dummy_reward_fn(completions, **kwargs):
        rewards = []
        for comp in completions:
            text = comp[0]["content"] if isinstance(comp, list) else str(comp)
            rewards.append(1.0 if "return" in text else 0.0)
        return rewards

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
        exclude_modules=LORA_EXCLUDE_REGEX,
    )

    # IMPORTANT GOTCHAS DISCOVERED FOR TRL + Ministral-3:
    # 1) MistralCommonBackend defaults to ValidationMode.serving, which rejects assistant-final turns
    #    inside trl's `get_chat_template_end_of_turn_token_id()` probe -> use `mode="agnostic"`.
    # 2) MistralCommonBackend lacks `.get_added_vocab()` expected by trl's `get_chat_template_end_of_turn_token_id()`
    #    -> provide a 1-line `.get_added_vocab` shim (or use PreTrainedTokenizerFast.from_pretrained(MODEL_ID)).
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, mode="agnostic")
    if not hasattr(tokenizer, "get_added_vocab"):
        tokenizer.get_added_vocab = lambda: {"</s>": tokenizer.eos_token_id}
    if getattr(tokenizer, "pad_token", None) is None:
        try:
            tokenizer.pad_token = tokenizer.eos_token
        except Exception as e:
            print(f"Note: could not set pad_token ({e})", flush=True)

    # Test 1: use_vllm=True, vllm_mode="colocate"
    print("--- Testing GRPOTrainer with use_vllm=True, vllm_mode='colocate' ---", flush=True)
    try:
        t0 = time.perf_counter()
        model = Mistral3ForConditionalGeneration.from_pretrained(
            MODEL_ID,
            dtype=torch.bfloat16,
        )
        for p in model.model.vision_tower.parameters():
            p.requires_grad_(False)
        for p in model.model.multi_modal_projector.parameters():
            p.requires_grad_(False)

        grpo_args = GRPOConfig(
            output_dir=out_dir,
            max_steps=1,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            num_generations=2,
            max_completion_length=64,
            bf16=True,
            gradient_checkpointing=True,
            learning_rate=1e-5,
            logging_steps=1,
            report_to="none",
            save_strategy="no",
            use_vllm=True,
            vllm_mode="colocate",
            vllm_gpu_memory_utilization=0.40,
            vllm_max_model_length=1024,
        )
        trainer = GRPOTrainer(
            model=model,
            reward_funcs=dummy_reward_fn,
            args=grpo_args,
            train_dataset=ds,
            processing_class=tokenizer,
            peft_config=lora_cfg,
        )
        leaked = [
            n
            for n, p in trainer.model.named_parameters()
            if ("vision_tower" in n or "multi_modal_projector" in n) and (p.requires_grad or "lora_" in n)
        ]
        print(f"GRPOTrainer (use_vllm=True, colocate) instantiated! Leaked vision/proj params: {len(leaked)}", flush=True)
        train_res = trainer.train()
        nvml_peak = get_nvml_used_gb(0)
        elapsed = time.perf_counter() - t0
        print(
            f"GRPOTrainer (use_vllm=True, colocate) 1-step train SUCCEEDED in {elapsed:.2f}s! "
            f"metrics={train_res.metrics} | NVML GPU used={nvml_peak:.2f} GB",
            flush=True,
        )
        shutil.rmtree(out_dir, ignore_errors=True)
        return
    except Exception:
        print("GRPOTrainer (use_vllm=True, colocate) FAILED with traceback:", flush=True)
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        sys.exit(2)


def phase_trl_grpo_no_vllm() -> None:
    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoTokenizer, Mistral3ForConditionalGeneration
    from trl import GRPOConfig, GRPOTrainer

    out_dir = "/scratch/tmp/smoke_grpo_mistral3_novllm"
    shutil.rmtree(out_dir, ignore_errors=True)

    dummy_prompts = [
        [{"role": "user", "content": "Write a C function `int add_ints(int a, int b)` returning `a + b`."}],
        [{"role": "user", "content": "Write a C function `int is_even(int x)` returning 1 if even else 0."}],
    ]
    ds = Dataset.from_dict({"prompt": dummy_prompts})

    def dummy_reward_fn(completions, **kwargs):
        return [1.0 if "return" in (c[0]["content"] if isinstance(c, list) else str(c)) else 0.0 for c in completions]

    lora_cfg = LoraConfig(
        r=32,
        lora_alpha=64,
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=LORA_TARGETS,
        exclude_modules=LORA_EXCLUDE_REGEX,
    )
    # IMPORTANT GOTCHAS DISCOVERED FOR TRL + Ministral-3:
    # 1) MistralCommonBackend defaults to ValidationMode.serving, which rejects assistant-final turns
    #    inside trl's `get_chat_template_end_of_turn_token_id()` probe -> use `mode="agnostic"`.
    # 2) MistralCommonBackend lacks `.get_added_vocab()` expected by trl's `get_chat_template_end_of_turn_token_id()`
    #    -> provide a 1-line `.get_added_vocab` shim (or use PreTrainedTokenizerFast.from_pretrained(MODEL_ID)).
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, mode="agnostic")
    if not hasattr(tokenizer, "get_added_vocab"):
        tokenizer.get_added_vocab = lambda: {"</s>": tokenizer.eos_token_id}
    if getattr(tokenizer, "pad_token", None) is None:
        try:
            tokenizer.pad_token = tokenizer.eos_token
        except Exception as e:
            print(f"Note: could not set pad_token ({e})", flush=True)

    t0 = time.perf_counter()
    model = Mistral3ForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    for p in model.model.vision_tower.parameters():
        p.requires_grad_(False)
    for p in model.model.multi_modal_projector.parameters():
        p.requires_grad_(False)

    grpo_args = GRPOConfig(
        output_dir=out_dir,
        max_steps=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        num_generations=2,
        max_completion_length=32,
        bf16=True,
        gradient_checkpointing=True,
        learning_rate=1e-5,
        logging_steps=1,
        report_to="none",
        save_strategy="no",
        use_vllm=False,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=dummy_reward_fn,
        args=grpo_args,
        train_dataset=ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )
    train_res = trainer.train()
    nvml_peak = get_nvml_used_gb(0)
    print(
        f"GRPOTrainer (use_vllm=False) 1-step train SUCCEEDED in {time.perf_counter() - t0:.2f}s! "
        f"metrics={train_res.metrics} | NVML GPU used={nvml_peak:.2f} GB",
        flush=True,
    )
    shutil.rmtree(out_dir, ignore_errors=True)


def print_versions() -> None:
    import accelerate
    import mistral_common
    import peft
    import torch
    import transformers
    import trl
    import vllm

    print("\n=== (g) Exact Package & CUDA Versions ===", flush=True)
    print(f"python:         {sys.version.split()[0]}", flush=True)
    print(f"torch:          {torch.__version__}", flush=True)
    print(f"cuda (torch):   {torch.version.cuda}", flush=True)
    print(f"gpu:            {torch.cuda.get_device_name(0)}", flush=True)
    print(f"transformers:   {transformers.__version__}", flush=True)
    print(f"vllm:           {vllm.__version__}", flush=True)
    print(f"trl:            {trl.__version__}", flush=True)
    print(f"peft:           {peft.__version__}", flush=True)
    print(f"accelerate:     {accelerate.__version__}", flush=True)
    print(f"mistral_common: {mistral_common.__version__}", flush=True)


def run_subphase(phase_name: str) -> int:
    print(f"\n>>> Launching isolated subprocess for phase: {phase_name}", flush=True)
    proc = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--phase", phase_name])
    return proc.returncode


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--phase",
        choices=["all", "hf", "vllm", "grpo", "grpo_novllm"],
        default="all",
    )
    args = parser.parse_args()

    if args.phase == "hf":
        phase_hf_lora_fwd_bwd()
        return
    if args.phase == "vllm":
        phase_vllm_standalone()
        return
    if args.phase == "grpo":
        phase_trl_grpo_check()
        return
    if args.phase == "grpo_novllm":
        phase_trl_grpo_no_vllm()
        return

    # Full orchestrated smoke test
    run_df("a - Before Model Download")

    rc_hf = run_subphase("hf")
    if rc_hf != 0:
        raise SystemExit(f"Phase hf failed with exit code {rc_hf}")

    rc_vllm = run_subphase("vllm")
    if rc_vllm != 0:
        raise SystemExit(f"Phase vllm failed with exit code {rc_vllm}")

    rc_grpo = run_subphase("grpo")
    if rc_grpo != 0:
        print(f"WARNING: Phase grpo exited with code {rc_grpo}; running grpo_novllm fallback check...", flush=True)
        run_subphase("grpo_novllm")

    run_df("g - After All Smoke Tests")
    print_versions()
    print("\n=== SMOKE TEST COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
