"""
Part 4 – LLM zero/few-shot and chain-of-thought prompting.

Supports:
  - microsoft/Phi-3-mini-4k-instruct
  - meta-llama/Llama-3.2-3B-Instruct  (set in config)

Uses bitsandbytes 4-bit quantisation when cfg.llm.use_4bit=True.
"""

from __future__ import annotations

import re
import time
from typing import Dict, List, Optional, Tuple

from tqdm import tqdm

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    pipeline,
)

from src.config import cfg, DEVICE, LABEL_NAMES
from src.utils import get_logger, compute_metrics, save_metrics, Timer

log = get_logger(__name__)

EMOTION_LIST_STR = ", ".join(LABEL_NAMES)

# ── Few-shot examples (fixed for reproducibility) ────────────────────────────
FEW_SHOT_POOL: List[Tuple[str, str]] = [
    ("i feel so happy today everything is going wonderfully", "joy"),
    ("i am terrified of what might happen next", "fear"),
    ("i am furious that they lied to me again", "anger"),
    ("i miss her so much it hurts to breathe", "sadness"),
    ("i adore you with all my heart", "love"),
    ("i cannot believe what just happened that was unexpected", "surprise"),
    ("i am heartbroken after what he said to me", "sadness"),
    ("i am delighted to share the good news with you", "joy"),
]

# ── Prompt builders ───────────────────────────────────────────────────────────

def _zero_shot_prompt(text: str) -> str:
    return (
        f"Classify the emotion in the following text into exactly one of: "
        f"{EMOTION_LIST_STR}.\n"
        f"Text: \"{text}\"\n"
        f"Answer with only the emotion label and nothing else.\n"
        f"Emotion:"
    )


def _few_shot_prompt(text: str, n_examples: int) -> str:
    examples = FEW_SHOT_POOL[:n_examples]
    shots = "\n".join(
        f"Text: \"{t}\"\nEmotion: {e}" for t, e in examples
    )
    return (
        f"Classify the emotion in the text. Choose from: {EMOTION_LIST_STR}.\n\n"
        f"Examples:\n{shots}\n\n"
        f"Text: \"{text}\"\n"
        f"Answer with only the emotion label.\n"
        f"Emotion:"
    )


def _chain_of_thought_prompt(text: str) -> str:
    return (
        f"You are an expert in emotion recognition.\n"
        f"Analyse the text step by step, then give a final emotion label "
        f"from: {EMOTION_LIST_STR}.\n\n"
        f"Text: \"{text}\"\n\n"
        f"Step 1 – identify emotional keywords.\n"
        f"Step 2 – determine the overall sentiment.\n"
        f"Step 3 – select the single best emotion label.\n\n"
        f"Final answer (one word only): "
    )


# ── Output parser ─────────────────────────────────────────────────────────────

def _parse_label(raw: str) -> int:
    """
    Extract the first occurrence of a valid emotion label from raw LLM output.
    Returns -1 if no label is found (treated as parse failure).
    """
    cleaned = raw.strip().lower()
    # Try exact match first
    for idx, lbl in enumerate(LABEL_NAMES):
        if cleaned.startswith(lbl):
            return idx
    # Search anywhere in the output
    for idx, lbl in enumerate(LABEL_NAMES):
        if re.search(r"\b" + lbl + r"\b", cleaned):
            return idx
    return -1   # parse failure


# ── Model loader ──────────────────────────────────────────────────────────────

def load_llm(model_name: str = cfg.llm.model_name, use_4bit: bool = cfg.llm.use_4bit):
    """
    Load the LLM, choosing the best available precision:
      - CUDA present  → 4-bit NF4 quantisation via bitsandbytes (if requested)
      - MPS / CPU     → float16, no quantisation (bitsandbytes requires CUDA)
    """
    cuda_available = torch.cuda.is_available()

    # 4-bit quantisation only works on CUDA
    bnb_cfg = None
    if use_4bit and cuda_available:
        try:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
            log.info("Loading LLM: %s  (4-bit NF4) …", model_name)
        except Exception as e:
            log.warning("bitsandbytes unavailable (%s); falling back to fp16.", e)
    elif use_4bit and not cuda_available:
        log.warning(
            "4-bit quantisation requested but CUDA not available (device=%s). "
            "Loading in float16 instead.", torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        )

    # float16 on MPS produces garbage tokens; CPU float32 is faster than MPS
    # for sequential autoregressive generation on small models (<2B params).
    if cuda_available:
        load_dtype  = torch.float16
        target_device = None   # device_map="auto" handles it
    else:
        load_dtype    = torch.float32
        target_device = torch.device("cpu")

    if bnb_cfg is None:
        device_label = "cuda" if cuda_available else "cpu"
        log.info("Loading LLM: %s  (float%s on %s) …", model_name,
                 "16" if load_dtype == torch.float16 else "32", device_label)

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_cfg,
        device_map="auto" if cuda_available else None,
        trust_remote_code=False,
        dtype=load_dtype,
        attn_implementation="eager",
    )

    if target_device is not None:
        model = model.to(target_device)

    model.eval()
    log.info("LLM loaded on %s.", next(model.parameters()).device)
    return model, tokenizer


# ── Batch inference ───────────────────────────────────────────────────────────

def _generate_single(
    prompt: str,
    model,
    tokenizer,
    max_new_tokens: int = cfg.llm.max_new_tokens,
) -> str:
    """
    Generate a response for one prompt using the model's chat template.
    Instruction-tuned models (Qwen, Phi, Llama) require the chat format —
    raw text input produces garbage output.
    """
    messages = [
        {"role": "system", "content": "You are an expert emotion classifier. Answer with only the emotion label."},
        {"role": "user",   "content": prompt},
    ]
    # Apply the tokeniser's built-in chat template (handles special tokens correctly)
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_ids = out_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_ids, skip_special_tokens=True).strip()


# ── Main evaluation routine ───────────────────────────────────────────────────

def evaluate_llm_prompting(
    texts: List[str],
    labels: List[int],
    model,
    tokenizer,
    strategy: str = "zero_shot",  # "zero_shot" | "few_shot_3" | "few_shot_8" | "cot"
    tag: str      = "",
) -> Dict:
    """
    Run a prompting strategy over (texts, labels) and return full metrics.

    `strategy` controls which prompt builder is used.
    """
    assert strategy in {"zero_shot", "few_shot_3", "few_shot_8", "cot"}, \
        f"Unknown strategy: {strategy}"

    log.info("Running LLM strategy: %s  (%d samples) …", strategy, len(texts))

    prompts: List[str] = []
    for text in texts:
        if strategy == "zero_shot":
            prompts.append(_zero_shot_prompt(text))
        elif strategy == "few_shot_3":
            prompts.append(_few_shot_prompt(text, 3))
        elif strategy == "few_shot_8":
            prompts.append(_few_shot_prompt(text, 8))
        else:  # cot
            prompts.append(_chain_of_thought_prompt(text))

    preds: List[int] = []
    raw_outputs: List[str] = []
    parse_failures = 0

    start_time = time.perf_counter()
    pbar = tqdm(zip(prompts, texts), total=len(texts),
                desc=f"LLM {strategy}", unit="sample", dynamic_ncols=True)
    for i, (prompt, text) in enumerate(pbar):
        raw = _generate_single(prompt, model, tokenizer)
        pred = _parse_label(raw)
        if pred == -1:
            parse_failures += 1
            # Fall back to most common class (sadness = 0) on parse failure
            pred = 0
        preds.append(pred)
        raw_outputs.append(raw)
        pbar.set_postfix(pred=LABEL_NAMES[pred], parse_fail=parse_failures)

        if i < 3:
            log.info(
                "  [Example %d] text='%s…'  raw='%s'  pred=%s",
                i, text[:40], raw[:60], LABEL_NAMES[pred],
            )

    inference_time = time.perf_counter() - start_time

    metrics = compute_metrics(labels, preds)
    metrics["inference_time_s"]  = inference_time
    metrics["samples_per_sec"]   = len(texts) / inference_time
    metrics["parse_failures"]    = parse_failures
    metrics["parse_failure_rate"] = parse_failures / len(texts)
    metrics["strategy"]          = strategy

    log.info(
        "Strategy=%s  acc=%.4f  macro_f1=%.4f  parse_failures=%d/%.0f",
        strategy, metrics["accuracy"], metrics["macro_f1"],
        parse_failures, len(texts),
    )
    log.info("\n%s", metrics["classification_report"])

    save_metrics(metrics, f"llm_{strategy}{tag}_metrics.json")
    return metrics, preds, prompts, raw_outputs
