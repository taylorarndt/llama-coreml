#!/usr/bin/env python3
"""
convert_to_coreml.py
--------------------
Converts the locally-saved Llama 3.2 1B Instruct model to Core ML format
with stateful KV cache, then applies INT4 per-block quantization.

Produces:
    Llama-3.2-1B-Instruct.mlpackage       (FP16)
    Llama-3.2-1B-Instruct-INT4.mlpackage   (INT4 per-block quantized)

Requirements:
    pip install torch==2.7.0 transformers coremltools==9.0 numpy

Usage:
    python convert_to_coreml.py

Run download_model.py first to obtain the weights in ./llama-3.2-1b-hf/.
"""

import os
import sys
import time
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Llama 3.2 1B architecture constants
# ---------------------------------------------------------------------------
HIDDEN_SIZE = 2048
NUM_LAYERS = 16
NUM_HEADS = 32          # query heads
NUM_KV_HEADS = 8        # grouped-query-attention KV heads
HEAD_DIM = HIDDEN_SIZE // NUM_HEADS   # 64
INTERMEDIATE_SIZE = 8192
VOCAB_SIZE = 128256
RMS_NORM_EPS = 1e-5
ROPE_THETA = 500000.0
MAX_SEQ_LEN = 2048

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(SCRIPT_DIR, "llama-3.2-1b-hf")
FP16_OUTPUT = os.path.join(SCRIPT_DIR, "Llama-3.2-1B-Instruct.mlpackage")
INT4_OUTPUT = os.path.join(SCRIPT_DIR, "Llama-3.2-1B-Instruct-INT4.mlpackage")


# ===========================================================================
# Building blocks -- all trace-friendly, no complex numbers
# ===========================================================================

class RMSNorm(nn.Module):
    """RMS normalization (Llama-style, no bias)."""
    def __init__(self, dim: int, eps: float = RMS_NORM_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x_normed = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x_normed).to(x.dtype)


def precompute_rope_sin_cos(seq_len: int, head_dim: int, theta: float = ROPE_THETA):
    """Precompute sin and cos tables for RoPE.

    Returns sin_table, cos_table each of shape (seq_len, head_dim).
    Uses the real-valued sin/cos decomposition -- NO torch.polar or
    complex numbers, which coremltools cannot handle.

    Matches HuggingFace's Llama implementation which duplicates the half-dim
    frequencies: [f0, f1, ..., f_{d/2-1}, f0, f1, ..., f_{d/2-1}]
    """
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # (seq_len, head_dim/2)

    # HF Llama concatenates [angles, angles] along the last dim
    emb = torch.cat([angles, angles], dim=-1)  # (seq_len, head_dim)

    sin_table = emb.sin()
    cos_table = emb.cos()
    return sin_table, cos_table


def apply_rope(x: torch.Tensor, sin: torch.Tensor, cos: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embeddings using the rotate_half scheme.

    Matches HuggingFace's Llama implementation exactly:
        rotate_half(x) = cat(-x[..., half:], x[..., :half])
        x_embed = x * cos + rotate_half(x) * sin

    x: (batch, num_heads, seq_len, head_dim)
    sin, cos: (seq_len, head_dim)
    """
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq, head_dim)
    sin = sin.unsqueeze(0).unsqueeze(0)

    # Use constant HEAD_DIM // 2 instead of x.shape[-1] // 2 to avoid
    # a traced int cast op that coremltools cannot convert.
    half = HEAD_DIM // 2  # 32
    x1 = x[..., :half]
    x2 = x[..., half:]
    rotate_half_x = torch.cat((-x2, x1), dim=-1)

    return x * cos + rotate_half_x * sin


class LlamaAttention(nn.Module):
    """Grouped Query Attention with explicit KV cache state."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = NUM_HEADS
        self.num_kv_heads = NUM_KV_HEADS
        self.head_dim = HEAD_DIM
        self.num_kv_groups = NUM_HEADS // NUM_KV_HEADS  # 4

        self.q_proj = nn.Linear(HIDDEN_SIZE, NUM_HEADS * HEAD_DIM, bias=False)
        self.k_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.v_proj = nn.Linear(HIDDEN_SIZE, NUM_KV_HEADS * HEAD_DIM, bias=False)
        self.o_proj = nn.Linear(NUM_HEADS * HEAD_DIM, HIDDEN_SIZE, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sin_table: torch.Tensor,
        cos_table: torch.Tensor,
        causal_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_position: torch.Tensor,
    ):
        bsz, seq_len, _ = hidden_states.shape

        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        q = q.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(bsz, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # Apply RoPE -- index sin/cos by cache_position so each token gets
        # the correct positional encoding (not always position 0).
        sin_pos = torch.index_select(sin_table, 0, cache_position)
        cos_pos = torch.index_select(cos_table, 0, cache_position)
        q = apply_rope(q, sin_pos, cos_pos)
        k = apply_rope(k, sin_pos, cos_pos)

        # Update KV cache using torch.where + position mask
        # (scatter_along_axis in coremltools requires matching shapes, which
        # doesn't work for variable seq_len updates -- use mask-based update instead)
        k_cache = k_cache.to(k.dtype)
        v_cache = v_cache.to(v.dtype)

        # Create a boolean mask: True at the cache position(s) to update
        # For seq_len=1 decode (traced path): cache_position is (1,)
        arange = torch.arange(MAX_SEQ_LEN, device=k_cache.device)
        mask = (arange == cache_position[0]).view(1, 1, MAX_SEQ_LEN, 1)

        # Broadcast the new k/v values to full cache length, then select via mask
        k_new = k[:, :, 0:1, :].expand(-1, -1, MAX_SEQ_LEN, -1)
        v_new = v[:, :, 0:1, :].expand(-1, -1, MAX_SEQ_LEN, -1)
        k_cache = torch.where(mask, k_new, k_cache)
        v_cache = torch.where(mask, v_new, v_cache)

        # Expand KV heads for GQA using expand+reshape (traces cleanly)
        k_expanded = k_cache.unsqueeze(2).expand(
            bsz, self.num_kv_heads, self.num_kv_groups, MAX_SEQ_LEN, self.head_dim
        ).reshape(bsz, self.num_heads, MAX_SEQ_LEN, self.head_dim)

        v_expanded = v_cache.unsqueeze(2).expand(
            bsz, self.num_kv_heads, self.num_kv_groups, MAX_SEQ_LEN, self.head_dim
        ).reshape(bsz, self.num_heads, MAX_SEQ_LEN, self.head_dim)

        # Scaled dot-product attention
        scale = 1.0 / math.sqrt(self.head_dim)
        attn_weights = torch.matmul(q, k_expanded.transpose(-2, -1)) * scale
        attn_weights = attn_weights + causal_mask
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_output = torch.matmul(attn_weights, v_expanded)

        attn_output = attn_output.transpose(1, 2).reshape(bsz, seq_len, HIDDEN_SIZE)
        attn_output = self.o_proj(attn_output)

        return attn_output, k_cache, v_cache


class LlamaMLP(nn.Module):
    """Llama MLP with SiLU gating."""

    def __init__(self):
        super().__init__()
        self.gate_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.up_proj = nn.Linear(HIDDEN_SIZE, INTERMEDIATE_SIZE, bias=False)
        self.down_proj = nn.Linear(INTERMEDIATE_SIZE, HIDDEN_SIZE, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class LlamaDecoderLayer(nn.Module):
    """Single transformer decoder layer."""

    def __init__(self, layer_idx: int):
        super().__init__()
        self.self_attn = LlamaAttention(layer_idx)
        self.mlp = LlamaMLP()
        self.input_layernorm = RMSNorm(HIDDEN_SIZE)
        self.post_attention_layernorm = RMSNorm(HIDDEN_SIZE)

    def forward(
        self,
        hidden_states: torch.Tensor,
        sin_table: torch.Tensor,
        cos_table: torch.Tensor,
        causal_mask: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        cache_position: torch.Tensor,
    ):
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, k_cache, v_cache = self.self_attn(
            hidden_states, sin_table, cos_table, causal_mask,
            k_cache, v_cache, cache_position,
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, k_cache, v_cache


class LlamaForCoreML(nn.Module):
    """Complete Llama model wrapper designed for clean Core ML tracing.

    Inputs:
        input_ids:      (1, seq_len) -- token IDs
        causal_mask:    (1, 1, seq_len, MAX_SEQ_LEN) -- attention mask
        cache_position: (seq_len,) -- position indices for KV cache update
        k_cache_0..15, v_cache_0..15: KV cache state tensors

    Outputs:
        logits: (1, seq_len, VOCAB_SIZE)
        Updated KV cache tensors
    """

    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE)
        self.layers = nn.ModuleList(
            [LlamaDecoderLayer(i) for i in range(NUM_LAYERS)]
        )
        self.norm = RMSNorm(HIDDEN_SIZE)
        self.lm_head = nn.Linear(HIDDEN_SIZE, VOCAB_SIZE, bias=False)

        # Precompute RoPE sin/cos tables as buffers
        sin_table, cos_table = precompute_rope_sin_cos(MAX_SEQ_LEN, HEAD_DIM, ROPE_THETA)
        self.register_buffer("sin_table", sin_table)
        self.register_buffer("cos_table", cos_table)

    def forward(
        self,
        input_ids: torch.Tensor,
        causal_mask: torch.Tensor,
        cache_position: torch.Tensor,
        *kv_caches,
    ):
        """
        kv_caches: 32 tensors -- k_cache_0, v_cache_0, k_cache_1, v_cache_1, ...
        Each is (1, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM).
        """
        hidden_states = self.embed_tokens(input_ids)

        updated_caches = []
        for i, layer in enumerate(self.layers):
            k_cache = kv_caches[i * 2]
            v_cache = kv_caches[i * 2 + 1]
            hidden_states, k_cache_out, v_cache_out = layer(
                hidden_states,
                self.sin_table,
                self.cos_table,
                causal_mask,
                k_cache,
                v_cache,
                cache_position,
            )
            updated_caches.append(k_cache_out)
            updated_caches.append(v_cache_out)

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        return (logits, *updated_caches)


# ===========================================================================
# Weight loading -- map HF checkpoint to our wrapper
# ===========================================================================

def load_hf_weights(wrapper: LlamaForCoreML, model_dir: str):
    """Load weights from a HuggingFace Llama checkpoint into our wrapper."""
    from transformers import AutoModelForCausalLM

    print(f"  Loading HuggingFace model from {model_dir} ...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        model_dir, torch_dtype=torch.float16
    )
    hf_sd = hf_model.state_dict()

    mapping = {}
    mapping["embed_tokens.weight"] = "model.embed_tokens.weight"
    mapping["norm.weight"] = "model.norm.weight"
    mapping["lm_head.weight"] = "lm_head.weight"

    for i in range(NUM_LAYERS):
        prefix_ours = f"layers.{i}"
        prefix_hf = f"model.layers.{i}"
        mapping[f"{prefix_ours}.input_layernorm.weight"] = f"{prefix_hf}.input_layernorm.weight"
        mapping[f"{prefix_ours}.post_attention_layernorm.weight"] = f"{prefix_hf}.post_attention_layernorm.weight"
        mapping[f"{prefix_ours}.self_attn.q_proj.weight"] = f"{prefix_hf}.self_attn.q_proj.weight"
        mapping[f"{prefix_ours}.self_attn.k_proj.weight"] = f"{prefix_hf}.self_attn.k_proj.weight"
        mapping[f"{prefix_ours}.self_attn.v_proj.weight"] = f"{prefix_hf}.self_attn.v_proj.weight"
        mapping[f"{prefix_ours}.self_attn.o_proj.weight"] = f"{prefix_hf}.self_attn.o_proj.weight"
        mapping[f"{prefix_ours}.mlp.gate_proj.weight"] = f"{prefix_hf}.mlp.gate_proj.weight"
        mapping[f"{prefix_ours}.mlp.up_proj.weight"] = f"{prefix_hf}.mlp.up_proj.weight"
        mapping[f"{prefix_ours}.mlp.down_proj.weight"] = f"{prefix_hf}.mlp.down_proj.weight"

    new_sd = {}
    for our_key, hf_key in mapping.items():
        if hf_key not in hf_sd:
            print(f"  WARNING: HF key {hf_key} not found, skipping")
            continue
        new_sd[our_key] = hf_sd[hf_key]

    missing, unexpected = wrapper.load_state_dict(new_sd, strict=False)
    real_missing = [k for k in missing if k not in ("sin_table", "cos_table")]
    if real_missing:
        print(f"  WARNING: Missing keys: {real_missing}")
    if unexpected:
        print(f"  WARNING: Unexpected keys: {unexpected}")

    print(f"  Loaded {len(new_sd)} weight tensors successfully")
    del hf_model, hf_sd
    return wrapper


# ===========================================================================
# Core ML conversion
# ===========================================================================

def get_model_size_mb(path: str) -> float:
    """Get total size of a directory in MB."""
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for f in filenames:
            total += os.path.getsize(os.path.join(dirpath, f))
    return total / (1024 * 1024)


def main():
    print("=" * 70)
    print("Llama 3.2 1B Instruct -- Core ML Conversion Script")
    print("=" * 70)
    print()
    print(f"Model directory:  {MODEL_DIR}")
    print(f"FP16 output:      {FP16_OUTPUT}")
    print(f"INT4 output:      {INT4_OUTPUT}")
    print(f"Max sequence len: {MAX_SEQ_LEN}")
    print(f"Layers: {NUM_LAYERS}, Heads: {NUM_HEADS}, KV Heads: {NUM_KV_HEADS}")
    print()

    if not os.path.isdir(MODEL_DIR):
        print(f"ERROR: Model directory not found: {MODEL_DIR}")
        print("Run download_model.py first to download the weights.")
        sys.exit(1)

    # ------------------------------------------------------------------
    # Step 1: Build wrapper model and load weights
    # ------------------------------------------------------------------
    print("[1/6] Building wrapper model and loading weights...")
    start = time.time()

    wrapper = LlamaForCoreML()
    wrapper = load_hf_weights(wrapper, MODEL_DIR)
    wrapper.eval()
    wrapper = wrapper.to(torch.float16)

    elapsed = time.time() - start
    num_params = sum(p.numel() for p in wrapper.parameters())
    print(f"  Model built in {elapsed:.1f}s")
    print(f"  Parameters: {num_params:,}")
    print()

    # ------------------------------------------------------------------
    # Step 2: Trace with torch.jit.trace
    # ------------------------------------------------------------------
    print("[2/6] Tracing model with torch.jit.trace...")
    print("  Creating example inputs (seq_len=1, simulating single-token decode)...")
    start = time.time()

    trace_seq_len = 1
    example_input_ids = torch.zeros(1, trace_seq_len, dtype=torch.long)
    example_mask = torch.zeros(1, 1, trace_seq_len, MAX_SEQ_LEN, dtype=torch.float16)
    example_cache_pos = torch.zeros(trace_seq_len, dtype=torch.long)

    example_kv_caches = []
    for _ in range(NUM_LAYERS):
        example_kv_caches.append(
            torch.zeros(1, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM, dtype=torch.float16)
        )
        example_kv_caches.append(
            torch.zeros(1, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM, dtype=torch.float16)
        )

    trace_inputs = (example_input_ids, example_mask, example_cache_pos, *example_kv_caches)

    with torch.no_grad():
        traced_model = torch.jit.trace(wrapper, trace_inputs)

    elapsed = time.time() - start
    print(f"  Tracing completed in {elapsed:.1f}s")
    print()

    # ------------------------------------------------------------------
    # Step 3: Convert to Core ML
    # ------------------------------------------------------------------
    print("[3/6] Converting to Core ML (this will take several minutes)...")
    start = time.time()

    import coremltools as ct

    seq_dim = ct.RangeDim(lower_bound=1, upper_bound=MAX_SEQ_LEN, default=1)

    ct_inputs = [
        ct.TensorType(
            name="input_ids",
            shape=(1, seq_dim),
            dtype=np.int32,
        ),
        ct.TensorType(
            name="causal_mask",
            shape=(1, 1, seq_dim, MAX_SEQ_LEN),
            dtype=np.float16,
        ),
        ct.TensorType(
            name="cache_position",
            shape=(seq_dim,),
            dtype=np.int32,
        ),
    ]

    # Add all 32 KV cache tensors as explicit inputs (required for TorchScript).
    # TorchScript traced models need every traced input listed in ct.convert(inputs=...).
    # The states= parameter cannot substitute for TorchScript inputs.
    kv_cache_shape = (1, NUM_KV_HEADS, MAX_SEQ_LEN, HEAD_DIM)
    for i in range(NUM_LAYERS):
        ct_inputs.append(
            ct.TensorType(
                name=f"k_cache_{i}",
                shape=kv_cache_shape,
                dtype=np.float16,
            )
        )
        ct_inputs.append(
            ct.TensorType(
                name=f"v_cache_{i}",
                shape=kv_cache_shape,
                dtype=np.float16,
            )
        )

    ct_outputs = [
        ct.TensorType(name="logits", dtype=np.float16),
    ]

    # Add all 32 updated KV cache tensors as explicit outputs.
    # The model returns (logits, k_cache_0, v_cache_0, k_cache_1, v_cache_1, ...)
    for i in range(NUM_LAYERS):
        ct_outputs.append(ct.TensorType(name=f"k_cache_{i}_updated", dtype=np.float16))
        ct_outputs.append(ct.TensorType(name=f"v_cache_{i}_updated", dtype=np.float16))

    print(f"  Inputs:  {len(ct_inputs)} tensors (3 main + {NUM_LAYERS * 2} KV caches)")
    print(f"  Outputs: {len(ct_outputs)} tensors (1 logits + {NUM_LAYERS * 2} KV caches)")
    print(f"  Sequence length range: 1 to {MAX_SEQ_LEN}")
    print(f"  Compute precision: FLOAT16")
    print(f"  Minimum deployment target: iOS 18")
    print()
    print("  NOTE: KV caches are explicit I/O (not stateful). Stateful conversion")
    print("        can be layered on later once the base conversion is verified.")
    print()
    print("  Running ct.convert() -- this is the slow step, please wait...")

    mlmodel = ct.convert(
        traced_model,
        inputs=ct_inputs,
        outputs=ct_outputs,
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16,
        compute_units=ct.ComputeUnit.ALL,
        convert_to="mlprogram",
        skip_model_load=False,
    )

    elapsed = time.time() - start
    print(f"  Conversion completed in {elapsed:.1f}s")
    print()

    # ------------------------------------------------------------------
    # Step 4: Set metadata and save FP16 model
    # ------------------------------------------------------------------
    print("[4/6] Saving FP16 model...")
    start = time.time()

    mlmodel.author = "Converted with coremltools"
    mlmodel.short_description = (
        "Llama 3.2 1B Instruct -- FP16 Core ML model with explicit KV cache I/O. "
        "Requires iOS 18+ / macOS 15+."
    )
    mlmodel.input_description["input_ids"] = "Token IDs, shape (1, seq_len)"
    mlmodel.input_description["causal_mask"] = (
        "Causal attention mask, shape (1, 1, seq_len, 2048). "
        "0 = attend, large negative = mask."
    )
    mlmodel.input_description["cache_position"] = (
        "Position indices for KV cache update, shape (seq_len,)"
    )
    for i in range(NUM_LAYERS):
        mlmodel.input_description[f"k_cache_{i}"] = (
            f"Key cache for layer {i}, shape (1, {NUM_KV_HEADS}, {MAX_SEQ_LEN}, {HEAD_DIM})"
        )
        mlmodel.input_description[f"v_cache_{i}"] = (
            f"Value cache for layer {i}, shape (1, {NUM_KV_HEADS}, {MAX_SEQ_LEN}, {HEAD_DIM})"
        )
    mlmodel.output_description["logits"] = (
        "Next-token logits, shape (1, seq_len, 128256)"
    )
    for i in range(NUM_LAYERS):
        mlmodel.output_description[f"k_cache_{i}_updated"] = (
            f"Updated key cache for layer {i}"
        )
        mlmodel.output_description[f"v_cache_{i}_updated"] = (
            f"Updated value cache for layer {i}"
        )

    mlmodel.save(FP16_OUTPUT)
    elapsed = time.time() - start
    fp16_size = get_model_size_mb(FP16_OUTPUT)
    print(f"  Saved to: {FP16_OUTPUT}")
    print(f"  Size: {fp16_size:.1f} MB")
    print(f"  Save time: {elapsed:.1f}s")
    print()

    # ------------------------------------------------------------------
    # Step 5: INT4 per-block quantization
    # ------------------------------------------------------------------
    print("[5/6] Applying INT4 per-block quantization...")
    print("  Mode: linear_symmetric")
    print("  Granularity: per_block (block_size=32)")
    print("  Note: embed_tokens and lm_head share weights (weight tying),")
    print("        so both are quantized uniformly to avoid config conflicts.")
    print("  Weight threshold: 512 elements")
    start = time.time()

    import coremltools.optimize as cto

    global_config = cto.coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int4",
        granularity="per_block",
        block_size=32,
        weight_threshold=512,
    )

    # Quantize all ops uniformly. embed_tokens and lm_head share the same
    # weight tensor (weight tying), so they must use the same config --
    # skipping gather but quantizing linear would create a conflict.
    config = cto.coreml.OptimizationConfig(global_config=global_config)

    quantized_model = cto.coreml.linear_quantize_weights(mlmodel, config=config)

    elapsed = time.time() - start
    print(f"  Quantization completed in {elapsed:.1f}s")
    print()

    # ------------------------------------------------------------------
    # Step 6: Save INT4 model
    # ------------------------------------------------------------------
    print("[6/6] Saving INT4 quantized model...")
    start = time.time()

    quantized_model.author = "Converted with coremltools"
    quantized_model.short_description = (
        "Llama 3.2 1B Instruct -- INT4 per-block quantized Core ML model "
        "with explicit KV cache I/O. Requires iOS 18+ / macOS 15+."
    )

    quantized_model.save(INT4_OUTPUT)
    elapsed = time.time() - start
    int4_size = get_model_size_mb(INT4_OUTPUT)
    print(f"  Saved to: {INT4_OUTPUT}")
    print(f"  Size: {int4_size:.1f} MB")
    print(f"  Save time: {elapsed:.1f}s")
    print()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    reduction = (1.0 - int4_size / fp16_size) * 100 if fp16_size > 0 else 0
    print("=" * 70)
    print("CONVERSION COMPLETE")
    print("=" * 70)
    print()
    print(f"  FP16 model:  {FP16_OUTPUT}")
    print(f"               {fp16_size:.1f} MB")
    print()
    print(f"  INT4 model:  {INT4_OUTPUT}")
    print(f"               {int4_size:.1f} MB")
    print()
    print(f"  Size reduction: {reduction:.1f}%")
    print()
    print("Architecture:")
    print(f"  Hidden size:      {HIDDEN_SIZE}")
    print(f"  Layers:           {NUM_LAYERS}")
    print(f"  Query heads:      {NUM_HEADS}")
    print(f"  KV heads:         {NUM_KV_HEADS} (GQA)")
    print(f"  Head dim:         {HEAD_DIM}")
    print(f"  Intermediate:     {INTERMEDIATE_SIZE}")
    print(f"  Vocab size:       {VOCAB_SIZE}")
    print(f"  Max seq length:   {MAX_SEQ_LEN}")
    print(f"  RoPE theta:       {ROPE_THETA}")
    print()
    print("Core ML config:")
    print(f"  Format:           mlprogram (.mlpackage)")
    print(f"  Compute precision: FLOAT16")
    print(f"  Deployment target: iOS 18+")
    print(f"  KV cache:         Explicit I/O ({NUM_LAYERS} layers x 2 = {NUM_LAYERS * 2} tensors)")
    print(f"  Sequence length:  RangeDim(1, {MAX_SEQ_LEN})")
    print()
    print("To use in Swift:")
    print("  let config = MLModelConfiguration()")
    print("  config.computeUnits = .all")
    print("  let model = try MLModel(contentsOf: modelURL, configuration: config)")
    print("  // Pass KV caches as inputs, read updated caches from outputs.")
    print("  // Feed updated caches back as inputs on the next inference step.")
    print()
    print("=" * 70)


if __name__ == "__main__":
    main()
