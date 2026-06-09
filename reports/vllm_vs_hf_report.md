# vLLM vs HuggingFace Benchmark Report

**Generated**: 2026-06-09 16:27:42
**Model**: `/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct`
**Batch sizes**: [1, 2, 4, 8]
**Prompt lengths**: [32, 128, 512]
**Output lengths**: [32, 64]

## GPU Information
- Device: `NVIDIA GeForce RTX 3060`
- Memory: 12.0 GB
- CUDA Version: 12.8
- Torch Version: 2.10.0+cu128
- cuda:0: GPU util 2%, Memory 782/12288 MB

## Metrics Definitions

| Metric | Description |
|--------|-------------|
| **TPOT** | Time Per Output Token (ms) = total_ms / (batch_size * output_len) |
| **Throughput** | Tokens per second = (batch_size * output_len) / (total_ms / 1000) |
| **Prefill** | Prompt processing latency (ms) — HF: prefill-only forward pass; vLLM: not publicly exposed (shown as 0) |
| **Total** | End-to-end generate time (CUDA event timed) |

> **Note**: vLLM does not expose prefill/decode timing via its public API. All comparative metrics (throughput, TPOT) use total_ms for both backends. Prefill_ms is shown as 0 for vLLM — only total_ms is meaningful there.

## Throughput Comparison (tokens/s)

| Batch | Prompt Len | Output Len | HF tokens/s | vLLM tokens/s | Speedup |
|-------|------------|------------|-------------|---------------|---------|
| 1 | 32 | 32 | 45.22 | 220.86 | 4.88x |
| 1 | 32 | 64 | 43.91 | 223.66 | 5.09x |
| 1 | 128 | 32 | 42.85 | 218.45 | 5.10x |
| 1 | 128 | 64 | 38.33 | 223.08 | 5.82x |
| 1 | 512 | 32 | 40.97 | 220.18 | 5.37x |
| 1 | 512 | 64 | 45.65 | 214.80 | 4.71x |
| 2 | 32 | 32 | 91.27 | 391.67 | 4.29x |
| 2 | 32 | 64 | 87.17 | 423.71 | 4.86x |
| 2 | 128 | 32 | 71.26 | 410.33 | 5.76x |
| 2 | 128 | 64 | 71.43 | 421.80 | 5.91x |
| 2 | 512 | 32 | 70.57 | 407.97 | 5.78x |
| 2 | 512 | 64 | 67.98 | 416.97 | 6.13x |
| 4 | 32 | 32 | 137.30 | 776.62 | 5.66x |
| 4 | 32 | 64 | 142.56 | 802.26 | 5.63x |
| 4 | 128 | 32 | 144.16 | 773.76 | 5.37x |
| 4 | 128 | 64 | 138.35 | 813.94 | 5.88x |
| 4 | 512 | 32 | 142.63 | 774.87 | 5.43x |
| 4 | 512 | 64 | 139.82 | 813.78 | 5.82x |
| 8 | 32 | 32 | 283.69 | 1510.49 | 5.32x |
| 8 | 32 | 64 | 285.76 | 1599.80 | 5.60x |
| 8 | 128 | 32 | 262.37 | 1497.97 | 5.71x |
| 8 | 128 | 64 | 270.91 | 1705.65 | 6.30x |
| 8 | 512 | 32 | 274.95 | 1613.18 | 5.87x |
| 8 | 512 | 64 | 253.36 | 1698.08 | 6.70x |

## Batch Scalability Analysis

| Batch | HF tokens/s | vLLM tokens/s | HF Scaling | vLLM Scaling |
|-------|-------------|---------------|------------|--------------|
| 1 | 38.33 | 223.08 | 1.00x | 1.00x |
| 2 | 71.43 | 421.80 | 1.86x | 1.89x |
| 4 | 138.35 | 813.94 | 1.94x | 1.93x |
| 8 | 270.91 | 1705.65 | 1.96x | 2.10x |

## Key Findings

1. **Overall Speedup**: vLLM is on average **5.69x** faster (HF: 133.02 tokens/s, vLLM: 757.24 tokens/s)
2. **Best vLLM Performance**: batch=8, prompt_len=128, output_len=64 (1705.65 tokens/s)
3. **Batch Scaling**: vLLM shows better scaling with batch size
4. **Memory Efficiency**: vLLM uses PagedAttention for efficient KV cache management, significantly reducing peak memory usage
