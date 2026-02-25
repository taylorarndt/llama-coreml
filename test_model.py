#!/usr/bin/env python3
"""
test_model.py
-------------
Command-line utility to test both FP16 and INT4 Core ML Llama 3.2 1B models.

Reports:
    - Time to first token (TTFT)
    - Tokens per second (tok/s) during generation
    - Total generation time
    - Generated text

Usage:
    python test_model.py                                    # Test both models
    python test_model.py --variant int4                     # Test INT4 only
    python test_model.py --variant fp16                     # Test FP16 only
    python test_model.py --prompt "Hello world"             # Custom prompt
    python test_model.py --max-tokens 100                   # Generate up to 100 tokens
    python test_model.py --system "You are a pirate."       # Custom system prompt
    python test_model.py --no-chat                          # Raw prompt, no chat template
    python test_model.py --compute-units cpuAndGpu          # Use CPU+GPU (default: all)

Requirements:
    pip install coremltools numpy transformers
    macOS 15+ (Sequoia) or iOS 18+
"""

import argparse
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------------
# Constants matching convert_to_coreml.py
# ---------------------------------------------------------------------------
NUM_LAYERS = 16
NUM_KV_HEADS = 8
HEAD_DIM = 64
MAX_SEQ_LEN = 2048
VOCAB_SIZE = 128256

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "llama-3.2-1b-hf")
FP16_PATH = os.path.join(SCRIPT_DIR, "Llama-3.2-1B-Instruct.mlpackage")
INT4_PATH = os.path.join(SCRIPT_DIR, "Llama-3.2-1B-Instruct-INT4.mlpackage")

# Llama 3.2 stop tokens
STOP_TOKEN_IDS = {
    128001,  # <|end_of_text|>
    128009,  # <|eot_id|>
}


def build_causal_mask(seq_len: int, cache_position: int) -> np.ndarray:
    """Build the causal attention mask.

    For a decode step at position P with seq_len=1:
        mask[0, 0, 0, :P+1] = 0       (attend to all previous tokens + current)
        mask[0, 0, 0, P+1:] = -65504   (mask future positions, fp16 min)
    """
    mask = np.full((1, 1, seq_len, MAX_SEQ_LEN), -65504.0, dtype=np.float16)
    # For single-token decode: allow attending to positions 0..cache_position
    for i in range(seq_len):
        pos = cache_position + i
        mask[0, 0, i, : pos + 1] = 0.0
    return mask


def load_model(model_path: str, compute_units: str):
    """Load a Core ML model with the specified compute units."""
    import coremltools as ct

    unit_map = {
        "all": ct.ComputeUnit.ALL,
        "cpuAndGpu": ct.ComputeUnit.CPU_AND_GPU,
        "cpuAndNeuralEngine": ct.ComputeUnit.CPU_AND_NE,
        "cpuOnly": ct.ComputeUnit.CPU_ONLY,
    }
    units = unit_map.get(compute_units, ct.ComputeUnit.ALL)

    print(f"  Loading {os.path.basename(model_path)} ...")
    print(f"  Compute units: {compute_units}")
    start = time.time()
    model = ct.models.MLModel(model_path, compute_units=units)
    elapsed = time.time() - start
    print(f"  Model loaded in {elapsed:.1f}s")
    return model


def run_generation(model, tokenizer, input_ids: list, max_tokens: int, temperature: float):
    """Run autoregressive generation and return metrics.

    Args:
        input_ids: Pre-tokenized input IDs (from chat template or raw encode).

    Returns dict with: generated_text, ttft, tokens_per_second, total_time,
                       num_tokens, token_times
    """
    prompt_len = len(input_ids)

    # Initialize KV caches as zeros
    kv_cache_shape = (1, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM)
    kv_caches = {}
    for i in range(NUM_LAYERS):
        kv_caches[f"k_cache_{i}"] = np.zeros(kv_cache_shape, dtype=np.float16)
        kv_caches[f"v_cache_{i}"] = np.zeros(kv_cache_shape, dtype=np.float16)

    generated_ids = []
    token_times = []
    ttft = None

    # ---- Prefill: process prompt tokens one at a time ----
    # (Our model is traced with seq_len=1, so we feed one token at a time)
    total_start = time.time()

    for pos in range(prompt_len):
        token_id = input_ids[pos]
        token_input = np.array([[token_id]], dtype=np.int32)
        mask = build_causal_mask(1, pos)
        cache_pos = np.array([pos], dtype=np.int32)

        feed = {
            "input_ids": token_input,
            "causal_mask": mask,
            "cache_position": cache_pos,
        }
        feed.update(kv_caches)

        prediction = model.predict(feed)

        # Update KV caches from outputs
        for i in range(NUM_LAYERS):
            kv_caches[f"k_cache_{i}"] = prediction[f"k_cache_{i}_updated"]
            kv_caches[f"v_cache_{i}"] = prediction[f"v_cache_{i}_updated"]

    # Sample first generated token from the last prefill logits
    logits = prediction["logits"]  # (1, 1, vocab_size)
    logits = logits[0, 0, :]  # (vocab_size,)

    if temperature <= 0:
        next_token = int(np.argmax(logits))
    else:
        logits = logits.astype(np.float32) / temperature
        logits_max = np.max(logits)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / np.sum(exp_logits)
        next_token = int(np.random.choice(len(probs), p=probs))

    ttft = time.time() - total_start
    generated_ids.append(next_token)

    if next_token in STOP_TOKEN_IDS:
        total_time = time.time() - total_start
        return {
            "generated_text": tokenizer.decode(generated_ids, skip_special_tokens=True),
            "ttft": ttft,
            "tokens_per_second": 0,
            "total_time": total_time,
            "num_tokens": 1,
            "token_times": [],
            "prompt_tokens": prompt_len,
        }

    # ---- Decode: generate remaining tokens one at a time ----
    current_pos = prompt_len
    decode_start = time.time()

    for step in range(max_tokens - 1):
        token_start = time.time()

        token_input = np.array([[next_token]], dtype=np.int32)
        mask = build_causal_mask(1, current_pos)
        cache_pos = np.array([current_pos], dtype=np.int32)

        feed = {
            "input_ids": token_input,
            "causal_mask": mask,
            "cache_position": cache_pos,
        }
        feed.update(kv_caches)

        prediction = model.predict(feed)

        # Update KV caches
        for i in range(NUM_LAYERS):
            kv_caches[f"k_cache_{i}"] = prediction[f"k_cache_{i}_updated"]
            kv_caches[f"v_cache_{i}"] = prediction[f"v_cache_{i}_updated"]

        logits = prediction["logits"][0, 0, :]

        if temperature <= 0:
            next_token = int(np.argmax(logits))
        else:
            logits = logits.astype(np.float32) / temperature
            logits_max = np.max(logits)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits)
            next_token = int(np.random.choice(len(probs), p=probs))

        token_time = time.time() - token_start
        token_times.append(token_time)
        generated_ids.append(next_token)
        current_pos += 1

        if next_token in STOP_TOKEN_IDS:
            break
        if current_pos >= MAX_SEQ_LEN:
            break

    total_time = time.time() - total_start
    decode_time = time.time() - decode_start
    num_decode_tokens = len(token_times)
    tps = num_decode_tokens / decode_time if decode_time > 0 else 0

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)

    return {
        "generated_text": generated_text,
        "ttft": ttft,
        "tokens_per_second": tps,
        "total_time": total_time,
        "num_tokens": len(generated_ids),
        "token_times": token_times,
        "prompt_tokens": prompt_len,
    }


def print_results(variant: str, results: dict):
    """Print generation results in a formatted table."""
    print()
    print(f"  {'=' * 60}")
    print(f"  {variant} Results")
    print(f"  {'=' * 60}")
    print(f"  Prompt tokens:      {results['prompt_tokens']}")
    print(f"  Generated tokens:   {results['num_tokens']}")
    print(f"  Time to first token: {results['ttft'] * 1000:.1f} ms")
    print(f"  Decode tok/s:       {results['tokens_per_second']:.1f}")
    print(f"  Total time:         {results['total_time']:.2f}s")

    if results["token_times"]:
        avg_ms = np.mean(results["token_times"]) * 1000
        p50_ms = np.median(results["token_times"]) * 1000
        p95_ms = np.percentile(results["token_times"], 95) * 1000
        print(f"  Avg token latency:  {avg_ms:.1f} ms")
        print(f"  P50 token latency:  {p50_ms:.1f} ms")
        print(f"  P95 token latency:  {p95_ms:.1f} ms")

    print(f"  {'=' * 60}")
    print(f"  Generated text:")
    print(f"  {'-' * 60}")
    for line in results["generated_text"].split("\n"):
        print(f"  {line}")
    print(f"  {'-' * 60}")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Test Core ML Llama 3.2 1B models (FP16 and INT4)"
    )
    parser.add_argument(
        "--variant",
        choices=["fp16", "int4", "both"],
        default="both",
        help="Which model variant to test (default: both)",
    )
    parser.add_argument(
        "--prompt",
        default="What is the capital of France?",
        help="Prompt to generate from (default: 'What is the capital of France?')",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50,
        help="Maximum tokens to generate (default: 50)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Sampling temperature. 0 = greedy (default: 0.0)",
    )
    parser.add_argument(
        "--system",
        default="You are a helpful assistant.",
        help="System prompt (default: 'You are a helpful assistant.')",
    )
    parser.add_argument(
        "--no-chat",
        action="store_true",
        help="Skip chat template, use raw prompt directly",
    )
    parser.add_argument(
        "--compute-units",
        choices=["all", "cpuAndGpu", "cpuAndNeuralEngine", "cpuOnly"],
        default="all",
        help="Core ML compute units (default: all)",
    )
    args = parser.parse_args()

    print("=" * 70)
    print("Llama 3.2 1B Instruct -- Core ML Test Utility")
    print("=" * 70)
    print()
    print(f"Prompt:        \"{args.prompt}\"")
    if not args.no_chat:
        print(f"System:        \"{args.system}\"")
    print(f"Chat template: {'OFF (raw)' if args.no_chat else 'ON'}")
    print(f"Max tokens:    {args.max_tokens}")
    print(f"Temperature:   {args.temperature}")
    print(f"Compute units: {args.compute_units}")
    print(f"Variant(s):    {args.variant}")
    print()

    # Load tokenizer
    print("[1] Loading tokenizer...")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    print(f"  Vocab size: {tokenizer.vocab_size}")

    # Tokenize prompt
    if args.no_chat:
        input_ids = tokenizer.encode(args.prompt, add_special_tokens=True)
        print(f"  Mode: raw (no chat template)")
    else:
        messages = [
            {"role": "system", "content": args.system},
            {"role": "user", "content": args.prompt},
        ]
        result = tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        input_ids = result["input_ids"]
        print(f"  Mode: chat template (Llama 3.2 Instruct format)")

    print(f"  Prompt tokens: {len(input_ids)}")
    print()

    variants_to_test = []
    if args.variant in ("fp16", "both"):
        if os.path.isdir(FP16_PATH):
            variants_to_test.append(("FP16", FP16_PATH))
        else:
            print(f"WARNING: FP16 model not found at {FP16_PATH}, skipping")
    if args.variant in ("int4", "both"):
        if os.path.isdir(INT4_PATH):
            variants_to_test.append(("INT4", INT4_PATH))
        else:
            print(f"WARNING: INT4 model not found at {INT4_PATH}, skipping")

    if not variants_to_test:
        print("ERROR: No models found to test.")
        sys.exit(1)

    all_results = {}
    for idx, (variant_name, model_path) in enumerate(variants_to_test):
        print(f"[{idx + 2}] Testing {variant_name} model...")
        model = load_model(model_path, args.compute_units)
        print(f"  Generating (max {args.max_tokens} tokens)...")
        results = run_generation(
            model, tokenizer, input_ids, args.max_tokens, args.temperature
        )
        print_results(variant_name, results)
        all_results[variant_name] = results
        del model

    # Comparison table if both were tested
    if len(all_results) == 2 and "FP16" in all_results and "INT4" in all_results:
        fp16 = all_results["FP16"]
        int4 = all_results["INT4"]
        print("=" * 70)
        print("COMPARISON")
        print("=" * 70)
        print(f"  {'Metric':<25} {'FP16':>12} {'INT4':>12} {'Diff':>12}")
        print(f"  {'-' * 61}")
        print(f"  {'TTFT (ms)':<25} {fp16['ttft']*1000:>11.1f} {int4['ttft']*1000:>11.1f} {(int4['ttft']-fp16['ttft'])*1000:>+11.1f}")
        print(f"  {'Decode tok/s':<25} {fp16['tokens_per_second']:>11.1f} {int4['tokens_per_second']:>11.1f} {int4['tokens_per_second']-fp16['tokens_per_second']:>+11.1f}")
        print(f"  {'Total time (s)':<25} {fp16['total_time']:>11.2f} {int4['total_time']:>11.2f} {int4['total_time']-fp16['total_time']:>+11.2f}")
        print(f"  {'Generated tokens':<25} {fp16['num_tokens']:>11} {int4['num_tokens']:>11}")
        if fp16["token_times"] and int4["token_times"]:
            fp16_avg = np.mean(fp16["token_times"]) * 1000
            int4_avg = np.mean(int4["token_times"]) * 1000
            print(f"  {'Avg latency (ms)':<25} {fp16_avg:>11.1f} {int4_avg:>11.1f} {int4_avg-fp16_avg:>+11.1f}")
        print("=" * 70)
        print()


if __name__ == "__main__":
    main()
