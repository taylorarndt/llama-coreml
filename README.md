# Llama 3.2 1B Instruct — Core ML

Convert Meta's Llama 3.2 1B Instruct to Core ML format for on-device inference on iPhone, iPad, and Mac. Runs on the Apple Neural Engine back to the A11 chip (iPhone 8, 2017).

This repo produces two model variants:

- **FP16** — Full precision, 2,358 MB
- **INT4** — 4-bit per-block quantized, 664 MB (72% smaller, faster inference)

Both produce identical output quality for typical prompts.

## Why Core ML Instead of MLX

MLX is great if all your users have M-series chips. But Core ML runs on the Neural Engine across every Apple device back to 2017. If you care about reaching users on older iPhones and iPads, Core ML is the way to do it.

| Framework | Minimum Hardware | Neural Engine | Older Devices |
|-----------|-----------------|---------------|---------------|
| MLX | M1+ (2020) | No | No |
| Core ML | A11+ (2017) | Yes | Yes |

## Quick Start

### 1. Clone the repo

```bash
git clone https://github.com/taylorarndt/llama-coreml.git
cd llama-coreml
```

### 2. Set up Python environment

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch==2.7.0 transformers coremltools==9.0 numpy
```

**Pinned versions matter.** torch 2.7.0 and coremltools 9.0 are tested and working. Other versions may introduce tracing or conversion issues.

### 3. Download the model

```bash
python download_model.py
```

This downloads `meta-llama/Llama-3.2-1B-Instruct` from HuggingFace to `./llama-3.2-1b-hf/`. You need a HuggingFace account with access to the Llama model family. Run `huggingface-cli login` first if you have not already.

The download is about 2.3 GB.

### 4. Convert to Core ML

```bash
python convert_to_coreml.py
```

This runs six steps:

1. Build the PyTorch wrapper model and load HuggingFace weights
2. Trace the model with `torch.jit.trace`
3. Convert to Core ML with `coremltools`
4. Save the FP16 `.mlpackage`
5. Apply INT4 per-block quantization
6. Save the INT4 `.mlpackage`

Takes about 5-10 minutes depending on your machine. When done you will have:

```
Llama-3.2-1B-Instruct.mlpackage       (FP16, ~2,358 MB)
Llama-3.2-1B-Instruct-INT4.mlpackage  (INT4, ~664 MB)
```

### 5. Test the models

```bash
python test_model.py
```

This runs both variants with the default prompt "What is the capital of France?" using the Llama 3.2 Instruct chat template. Expected output: "The capital of France is Paris."

## Test Utility Options

```bash
# Test only the INT4 model
python test_model.py --variant int4

# Test only the FP16 model
python test_model.py --variant fp16

# Custom prompt
python test_model.py --prompt "Explain gravity in one sentence."

# Custom system prompt
python test_model.py --system "You are a pirate."

# Skip chat template and use raw prompt
python test_model.py --no-chat --prompt "The capital of France is"

# Generate more tokens
python test_model.py --max-tokens 200

# Use specific compute units
python test_model.py --compute-units cpuAndGpu
```

### Compute Unit Options

| Option | What It Uses |
|--------|-------------|
| `all` (default) | CPU + GPU + Neural Engine |
| `cpuAndGpu` | CPU + GPU only |
| `cpuAndNeuralEngine` | CPU + Neural Engine only |
| `cpuOnly` | CPU only |

### Metrics Reported

- **TTFT** — Time to first token (includes full prefill)
- **Decode tok/s** — Tokens generated per second after prefill
- **Avg / P50 / P95 token latency** — Per-token timing stats
- **Total time** — End-to-end generation time

## How the Model Works

### Architecture

Llama 3.2 1B is a decoder-only transformer with these specs:

| Parameter | Value |
|-----------|-------|
| Hidden size | 2,048 |
| Layers | 16 |
| Query heads | 32 |
| KV heads | 8 (Grouped Query Attention) |
| Head dimension | 64 |
| Intermediate size (MLP) | 8,192 |
| Vocabulary size | 128,256 |
| Max sequence length | 2,048 |
| RoPE theta | 500,000 |
| Activation | SiLU |
| Normalization | RMSNorm |

### Grouped Query Attention (GQA)

Instead of having one key-value head per query head (32 each), Llama 3.2 uses 8 KV heads shared across 32 query heads. Each KV head serves 4 query heads. This reduces memory usage and speeds up inference without significantly hurting quality.

### Rotary Position Embeddings (RoPE)

RoPE encodes the position of each token into the query and key vectors. Without it, the model has no idea what order the tokens appear in. The implementation uses HuggingFace's "rotate_half" scheme:

1. Split the vector in half: `[x1, x2]`
2. Create the rotated version: `[-x2, x1]`
3. Apply: `x * cos(position) + rotated_x * sin(position)`

The sin/cos tables are precomputed for all 2,048 positions and stored as model buffers.

### KV Cache

During text generation, the model processes one token at a time. The KV cache stores the key and value tensors from all previous tokens so they do not need to be recomputed. This model uses explicit KV cache I/O:

- **Inputs:** 32 cache tensors (16 layers x 2 for key and value), each shaped `(1, 8, 2048, 64)`
- **Outputs:** 32 updated cache tensors with the new token's key/value written in
- The host code (Python or Swift) passes caches in, gets updated caches back, and feeds them into the next step

### INT4 Quantization

The INT4 variant uses `linear_symmetric` quantization with block size 32. Every weight tensor with more than 512 elements is quantized to 4-bit integers with per-block scale factors. This cuts the model size by 72% and actually speeds up inference because there is less data to move through memory.

### Weight Tying

The embedding layer (`embed_tokens`) and the output projection (`lm_head`) share the same weight tensor. This is standard for Llama models. It means both layers must use the same quantization config — you cannot quantize one differently from the other.

### Chat Template

Llama 3.2 Instruct uses a specific chat format with special tokens:

```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a helpful assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>

What is the capital of France?<|eot_id|><|start_header_id|>assistant<|end_header_id|>

```

The model generates until it produces `<|eot_id|>` (token 128009) or `<|end_of_text|>` (token 128001).

## Adding the Model to a Swift App

### Step 1: Add the .mlpackage to your Xcode project

Drag `Llama-3.2-1B-Instruct-INT4.mlpackage` into your Xcode project. Xcode will compile it automatically. The compiled model will be included in your app bundle.

**Important:** The INT4 model is 664 MB. Consider using On-Demand Resources or hosting the model as a downloadable asset rather than bundling it directly.

### Step 2: Load the model

```swift
import CoreML

let config = MLModelConfiguration()
config.computeUnits = .all  // Uses Neural Engine when available

let model = try MLModel(
    contentsOf: Bundle.main.url(
        forResource: "Llama-3_2-1B-Instruct-INT4",
        withExtension: "mlmodelc"
    )!,
    configuration: config
)
```

### Step 3: Initialize the KV cache

```swift
let numLayers = 16
let numKVHeads = 8
let maxSeqLen = 2048
let headDim = 64

// Create zero-initialized KV caches
var kvCaches: [String: MLMultiArray] = [:]
for i in 0..<numLayers {
    let shape: [NSNumber] = [1, NSNumber(value: numKVHeads), NSNumber(value: maxSeqLen), NSNumber(value: headDim)]
    kvCaches["k_cache_\(i)"] = try MLMultiArray(shape: shape, dataType: .float16)
    kvCaches["v_cache_\(i)"] = try MLMultiArray(shape: shape, dataType: .float16)
}
```

### Step 4: Build the causal mask

```swift
func buildCausalMask(cachePosition: Int) -> MLMultiArray {
    let mask = try! MLMultiArray(
        shape: [1, 1, 1, NSNumber(value: maxSeqLen)],
        dataType: .float16
    )
    // Fill with large negative value (masked positions)
    for i in 0..<maxSeqLen {
        mask[[0, 0, 0, NSNumber(value: i)]] = NSNumber(value: Float16(-65504.0))
    }
    // Unmask positions 0 through cachePosition (attend to these)
    for i in 0...cachePosition {
        mask[[0, 0, 0, NSNumber(value: i)]] = NSNumber(value: Float16(0.0))
    }
    return mask
}
```

### Step 5: Run inference (one token at a time)

```swift
func predict(tokenID: Int, position: Int, kvCaches: inout [String: MLMultiArray]) throws -> MLMultiArray {
    let inputIDs = try MLMultiArray(shape: [1, 1], dataType: .int32)
    inputIDs[[0, 0]] = NSNumber(value: Int32(tokenID))

    let cachePosition = try MLMultiArray(shape: [1], dataType: .int32)
    cachePosition[0] = NSNumber(value: Int32(position))

    let mask = buildCausalMask(cachePosition: position)

    // Build the feature provider with all inputs
    var inputs: [String: MLFeatureValue] = [
        "input_ids": MLFeatureValue(multiArray: inputIDs),
        "causal_mask": MLFeatureValue(multiArray: mask),
        "cache_position": MLFeatureValue(multiArray: cachePosition),
    ]

    // Add KV caches
    for (name, array) in kvCaches {
        inputs[name] = MLFeatureValue(multiArray: array)
    }

    let provider = try MLDictionaryFeatureProvider(dictionary: inputs)
    let result = try model.prediction(from: provider)

    // Update KV caches from outputs
    for i in 0..<numLayers {
        kvCaches["k_cache_\(i)"] = result.featureValue(for: "k_cache_\(i)_updated")!.multiArrayValue!
        kvCaches["v_cache_\(i)"] = result.featureValue(for: "v_cache_\(i)_updated")!.multiArrayValue!
    }

    // Return logits
    return result.featureValue(for: "logits")!.multiArrayValue!
}
```

### Step 6: Generate text

```swift
func generate(promptTokenIDs: [Int], maxTokens: Int) throws -> [Int] {
    var kvCaches = initializeKVCaches()  // from Step 3
    var generatedTokens: [Int] = []

    // Prefill: process each prompt token
    for (position, tokenID) in promptTokenIDs.enumerated() {
        let logits = try predict(tokenID: tokenID, position: position, kvCaches: &kvCaches)

        // Only use logits from the last prompt token
        if position == promptTokenIDs.count - 1 {
            let nextToken = argmax(logits)  // greedy decoding
            generatedTokens.append(nextToken)
        }
    }

    // Decode: generate one token at a time
    var position = promptTokenIDs.count
    for _ in 1..<maxTokens {
        let lastToken = generatedTokens.last!

        // Stop on end tokens
        if lastToken == 128001 || lastToken == 128009 { break }

        let logits = try predict(tokenID: lastToken, position: position, kvCaches: &kvCaches)
        let nextToken = argmax(logits)
        generatedTokens.append(nextToken)
        position += 1
    }

    return generatedTokens
}
```

### Step 7: Tokenization

Core ML does not include a tokenizer. You need to handle tokenization in Swift. Options:

1. **swift-transformers** — The [swift-transformers](https://github.com/huggingface/swift-transformers) package from HuggingFace includes tokenizer support. Add it via SPM and load the tokenizer from the `llama-3.2-1b-hf/` directory.

2. **Bundle the tokenizer JSON** — Copy `tokenizer.json` and `tokenizer_config.json` from `llama-3.2-1b-hf/` into your app bundle and use swift-transformers to load them.

3. **Pre-tokenize on a server** — If you have a fixed set of prompts, tokenize them server-side and ship the token IDs.

Example using swift-transformers:

```swift
import Transformers

let tokenizer = try AutoTokenizer.from(pretrained: "meta-llama/Llama-3.2-1B-Instruct")

// Apply chat template
let messages: [[String: String]] = [
    ["role": "system", "content": "You are a helpful assistant."],
    ["role": "user", "content": "What is the capital of France?"],
]
let inputIDs = tokenizer.applyChatTemplate(messages, addGenerationPrompt: true)

// Decode output tokens
let text = tokenizer.decode(generatedTokens, skipSpecialTokens: true)
```

### Memory Considerations

| Variant | Model Size | Runtime Memory (approx) |
|---------|-----------|------------------------|
| FP16 | 2,358 MB | ~3 GB |
| INT4 | 664 MB | ~1.5 GB |

The INT4 model fits comfortably on devices with 4 GB RAM or more (iPhone 11 and later). On 3 GB devices (iPhone 8, SE 2nd gen), it will be tight — test thoroughly and handle memory warnings.

The KV cache alone is `16 layers x 2 x 8 heads x 2048 positions x 64 dims x 2 bytes = 64 MB`.

### On-Demand Resources

For production apps, do not bundle the model directly. Use On-Demand Resources (ODR) or host it as a downloadable asset:

```swift
// Download model from your server
let modelURL = try await downloadModel(from: remoteURL)
let model = try MLModel(contentsOf: modelURL, configuration: config)
```

This keeps your initial app download small and lets users download the model only when they need it.

## Model Inputs and Outputs

### Inputs (35 total)

| Name | Shape | Type | Description |
|------|-------|------|-------------|
| `input_ids` | `(1, seq_len)` | int32 | Token IDs |
| `causal_mask` | `(1, 1, seq_len, 2048)` | float16 | Attention mask. 0 = attend, -65504 = mask |
| `cache_position` | `(seq_len,)` | int32 | Position in the KV cache to write to |
| `k_cache_0..15` | `(1, 8, 2048, 64)` | float16 | Key cache for each layer |
| `v_cache_0..15` | `(1, 8, 2048, 64)` | float16 | Value cache for each layer |

### Outputs (33 total)

| Name | Shape | Type | Description |
|------|-------|------|-------------|
| `logits` | `(1, seq_len, 128256)` | float16 | Next-token logits |
| `k_cache_0_updated..15_updated` | `(1, 8, 2048, 64)` | float16 | Updated key cache |
| `v_cache_0_updated..15_updated` | `(1, 8, 2048, 64)` | float16 | Updated value cache |

### Sequence Length

The model accepts variable sequence length from 1 to 2048 tokens. In practice, feed one token at a time (seq_len=1) for both prefill and decode.

## Benchmark Results (M-series Mac)

| Metric | FP16 | INT4 |
|--------|------|------|
| Model size | 2,358 MB | 664 MB |
| TTFT (48 token prompt) | ~4,700 ms | ~3,400 ms |
| Decode speed | ~12 tok/s | ~15 tok/s |
| Avg token latency | ~85 ms | ~68 ms |

Results will vary by device. Neural Engine performance differs across chip generations. On newer chips (A15+, M1+), expect faster inference.

## Project Structure

```
llama-coreml/
  download_model.py       # Downloads Llama 3.2 1B from HuggingFace
  convert_to_coreml.py    # Converts to FP16 and INT4 Core ML
  test_model.py           # CLI test/benchmark utility
  README.md               # This file
  .gitignore              # Excludes model weights and .mlpackage files
```

After running the scripts:

```
llama-coreml/
  llama-3.2-1b-hf/                         # HuggingFace weights (not in git)
  Llama-3.2-1B-Instruct.mlpackage          # FP16 model (not in git)
  Llama-3.2-1B-Instruct-INT4.mlpackage     # INT4 model (not in git)
```

## Requirements

- macOS 15+ (Sequoia) or later
- Python 3.10+
- torch 2.7.0
- coremltools 9.0
- transformers
- numpy
- HuggingFace account with Llama access

For running the Core ML model in an app:
- iOS 18+ / macOS 15+ (deployment target)
- Xcode 16+

## Common Issues

### "Access denied" when downloading the model

You need to accept Meta's license agreement for Llama on HuggingFace. Go to [meta-llama/Llama-3.2-1B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct), accept the terms, and run `huggingface-cli login`.

### Conversion fails with dtype errors

Make sure you are using exactly `torch==2.7.0` and `coremltools==9.0`. Other versions may handle dtype casting differently.

### Model produces garbage output

If the model converts but produces incoherent text, the most likely cause is incorrect RoPE position indexing. The sin/cos tables must be indexed by `cache_position` (the actual position of each token), not by `seq_len` (which is always 1 during token-by-token inference). This repo already has the fix applied.

### INT4 quantization fails with weight tying error

The embedding layer and lm_head share weights. Both must use the same quantization config. Do not try to skip quantization on one but not the other. This repo uses uniform quantization for all layers.

### Out of memory on device

The INT4 model needs approximately 1.5 GB of runtime memory. If your device has less than 4 GB of RAM, you may hit memory pressure. Handle `didReceiveMemoryWarning` and consider limiting `maxSeqLen` to reduce KV cache size.

## Adapting for Other Models

This pipeline can be adapted for other Llama-family models. To convert a different model:

1. Update the architecture constants at the top of `convert_to_coreml.py` (hidden size, num layers, num heads, etc.)
2. Update `download_model.py` with the new model ID
3. If the model uses a different RoPE scheme or attention pattern, update accordingly

Models larger than 3B parameters may not fit on most mobile devices even with INT4 quantization. The 1B model is the sweet spot for mobile deployment.

## License

The conversion scripts in this repo are MIT licensed. The Llama 3.2 model weights are subject to [Meta's Llama license](https://llama.meta.com/llama3/license/).

## Credits

Built by [Taylor Arndt](https://github.com/taylorarndt) at [Techopolis](https://techopolis.app).

Conversion pipeline built entirely from the terminal using [Claude Code](https://claude.ai/claude-code).
