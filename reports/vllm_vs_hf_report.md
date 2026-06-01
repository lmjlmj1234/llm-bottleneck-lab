# vLLM vs HuggingFace Benchmark Report

**Generated**: 2026-06-01 16:31:03
**Model**: `/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct`
**Batch sizes**: [1, 2, 4, 8]
**Prompt lengths**: [32, 128, 512]
**Output lengths**: [32, 64]

## GPU Information
- Device: `NVIDIA GeForce RTX 3060`
- Memory: 12.0 GB

## Metrics Definitions

| Metric | Description |
|--------|-------------|
| **TPOT** | Time Per Output Token (ms) |
| **Throughput** | Tokens per second |
| **Prefill** | Prompt processing latency (ms) |
| **Decode** | Token generation latency (ms) |

## Throughput Comparison (tokens/s)

| Batch | Prompt Len | Output Len | HF tokens/s | vLLM tokens/s | Speedup |
|-------|------------|------------|-------------|---------------||--------|
| 1 | 32 | 32 | 41.58 | 297.44 | 7.15x |
| 1 | 32 | 64 | 47.39 | 311.01 | 6.56x |
| 1 | 128 | 32 | 47.22 | 345.11 | 7.31x |
| 1 | 128 | 64 | 48.61 | 271.53 | 5.59x |
| 1 | 512 | 32 | 46.23 | 323.66 | 7.00x |
| 1 | 512 | 64 | 47.67 | 325.96 | 6.84x |
| 2 | 32 | 32 | 88.24 | 596.41 | 6.76x |
| 2 | 32 | 64 | 96.13 | 640.36 | 6.66x |
| 2 | 128 | 32 | 72.72 | 602.10 | 8.28x |
| 2 | 128 | 64 | 77.16 | 621.19 | 8.05x |
| 2 | 512 | 32 | 77.26 | 604.84 | 7.83x |
| 2 | 512 | 64 | 72.01 | 565.44 | 7.85x |
| 4 | 32 | 32 | 151.69 | 1174.43 | 7.74x |
| 4 | 32 | 64 | 143.66 | 1270.74 | 8.85x |
| 4 | 128 | 32 | 149.06 | 1182.46 | 7.93x |
| 4 | 128 | 64 | 154.74 | 1256.46 | 8.12x |
| 4 | 512 | 32 | 159.19 | 1193.28 | 7.50x |
| 4 | 512 | 64 | 157.97 | 1262.31 | 7.99x |
| 8 | 32 | 32 | 323.60 | 2311.27 | 7.14x |
| 8 | 32 | 64 | 258.67 | 2405.82 | 9.30x |
| 8 | 128 | 32 | 284.14 | 2077.56 | 7.31x |
| 8 | 128 | 64 | 296.61 | 2455.69 | 8.28x |
| 8 | 512 | 32 | 269.67 | 1997.99 | 7.41x |
| 8 | 512 | 64 | 289.47 | 2143.11 | 7.40x |

## Batch Scalability Analysis

| Batch | HF tokens/s | vLLM tokens/s | HF Scaling | vLLM Scaling |
|-------|-------------|---------------|------------|--------------|
| 1 | 48.61 | 271.53 | 1.00x | 1.00x |
| 2 | 77.16 | 621.19 | 1.59x | 2.29x |
| 4 | 154.74 | 1256.46 | 2.01x | 2.02x |
| 8 | 296.61 | 2455.69 | 1.92x | 1.95x |

## Key Findings

1. **Overall Speedup**: vLLM is on average **7.71x** faster
2. **Best vLLM Performance**: batch=8, prompt_len=128 (2455.69 tokens/s)
3. **Batch Scaling**: vLLM shows better scaling with batch size
4. **Decode Phase Bottleneck**: vLLM's PagedAttention optimizes decode
