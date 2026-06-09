"""
Shared utility functions for LLM inference benchmarks.
"""

import time
import torch


def sync_device(device: str):
    if device.startswith("cuda"):
        torch.cuda.synchronize()


def reset_memory_stats(device: str):
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


def get_peak_memory_mb(device: str) -> float:
    if device.startswith("cuda"):
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


def get_torch_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "fp32":
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def cuda_timed(fn):
    """Decorator that wraps a function call with CUDA event timing.

    Returns (result, elapsed_ms).
    """
    start_event = torch.cuda.Event(enable_timing=True)
    end_event = torch.cuda.Event(enable_timing=True)
    start_event.record()
    result = fn()
    end_event.record()
    end_event.synchronize()
    return result, start_event.elapsed_time(end_event)


def generate_random_prompts(tokenizer, batch_size: int, prompt_len: int, seed: int = 42):
    """Generate random test prompts for benchmarking."""
    torch.manual_seed(seed)
    vocab_size = tokenizer.vocab_size
    input_ids = torch.randint(
        low=0,
        high=min(vocab_size, 100000),
        size=(batch_size, prompt_len),
        device="cpu",
        dtype=torch.long,
    )
    prompts = []
    for i in range(batch_size):
        text = tokenizer.decode(input_ids[i].tolist(), skip_special_tokens=True)
        if not text.strip():
            text = "The quick brown fox jumps over the lazy dog. " * (prompt_len // 8)
        prompts.append(text[:200])
    return prompts


def get_gpu_utilization_pynvml() -> dict:
    """Get GPU utilization via pynvml (in-process, no subprocess overhead)."""
    try:
        import pynvml
        pynvml.nvmlInit()
        device_count = pynvml.nvmlDeviceGetCount()
        stats = {}
        for i in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(i)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            stats[f"cuda:{i}"] = {
                "gpu_util_percent": util.gpu,
                "memory_used_mb": mem.used / (1024 ** 2),
                "memory_total_mb": mem.total / (1024 ** 2),
            }
        pynvml.nvmlShutdown()
        return stats
    except Exception:
        return {"cuda:0": {"gpu_util_percent": 0, "memory_used_mb": 0, "memory_total_mb": 0}}
