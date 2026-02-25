#!/usr/bin/env python3
"""
download_model.py
-----------------
Downloads meta-llama/Llama-3.2-1B-Instruct from Hugging Face and saves
the model weights and tokenizer to ./llama-3.2-1b-hf/.

Requirements:
    pip install torch transformers

Usage:
    python download_model.py

NOTE: You need to be logged in to Hugging Face and have accepted the
Llama 3.2 license agreement at:
    https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct

To log in from CLI:
    huggingface-cli login
"""

import os
import sys
import time

MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
SAVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llama-3.2-1b-hf")


def main():
    print("=" * 60)
    print("Llama 3.2 1B Instruct -- Model Download Script")
    print("=" * 60)
    print()
    print(f"Model: {MODEL_ID}")
    print(f"Save directory: {SAVE_DIR}")
    print()

    # ----------------------------------------------------------------
    # Step 1: Import dependencies
    # ----------------------------------------------------------------
    print("[1/4] Importing libraries...")
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
    except ImportError as e:
        print(f"ERROR: Missing dependency -- {e}")
        print("Install with: pip install torch transformers")
        sys.exit(1)
    print(f"  torch version: {torch.__version__}")
    print(f"  dtype: torch.float16")
    print()

    # ----------------------------------------------------------------
    # Step 2: Download tokenizer
    # ----------------------------------------------------------------
    print("[2/4] Downloading tokenizer...")
    start = time.time()
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    except Exception as e:
        print(f"ERROR downloading tokenizer: {e}")
        print()
        print("If you see an authentication error, make sure you:")
        print("  1. Have a Hugging Face account")
        print("  2. Accepted the Llama 3.2 license at:")
        print(f"     https://huggingface.co/{MODEL_ID}")
        print("  3. Logged in via: huggingface-cli login")
        sys.exit(1)
    elapsed = time.time() - start
    print(f"  Tokenizer downloaded in {elapsed:.1f}s")
    print(f"  Vocab size: {tokenizer.vocab_size}")
    print()

    # ----------------------------------------------------------------
    # Step 3: Download model weights
    # ----------------------------------------------------------------
    print("[3/4] Downloading model weights (this may take a few minutes)...")
    start = time.time()
    try:
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=torch.float16,
        )
    except Exception as e:
        print(f"ERROR downloading model: {e}")
        sys.exit(1)
    elapsed = time.time() - start
    print(f"  Model downloaded in {elapsed:.1f}s")

    # Print model info
    num_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {num_params:,} ({num_params / 1e9:.2f}B)")
    print(f"  Hidden size: {model.config.hidden_size}")
    print(f"  Layers: {model.config.num_hidden_layers}")
    print(f"  Attention heads: {model.config.num_attention_heads}")
    print(f"  KV heads: {model.config.num_key_value_heads}")
    print(f"  Vocab size: {model.config.vocab_size}")
    print()

    # ----------------------------------------------------------------
    # Step 4: Save to disk
    # ----------------------------------------------------------------
    print(f"[4/4] Saving model and tokenizer to {SAVE_DIR} ...")
    os.makedirs(SAVE_DIR, exist_ok=True)
    start = time.time()
    model.save_pretrained(SAVE_DIR)
    tokenizer.save_pretrained(SAVE_DIR)
    elapsed = time.time() - start
    print(f"  Saved in {elapsed:.1f}s")

    # Report disk usage
    total_bytes = 0
    for dirpath, _, filenames in os.walk(SAVE_DIR):
        for f in filenames:
            total_bytes += os.path.getsize(os.path.join(dirpath, f))
    print(f"  Total size on disk: {total_bytes / (1024 ** 3):.2f} GB")
    print()

    print("=" * 60)
    print("Download complete.")
    print(f"Model saved to: {SAVE_DIR}")
    print()
    print("Next step: python convert_to_coreml.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
