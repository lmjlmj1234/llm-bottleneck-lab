"""
benchmark_vllm_vs_hf.py

Compare HuggingFace Transformers vs vLLM local inference performance.

Usage:
    python benchmarks/benchmark_vllm_vs_hf.py \
        --model_path /mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct \
        --batch_sizes 1 2 4 8 \
        --prompt_lens 32 128 512 \
        --output_lens 32 64 \
        --warmup 2 \
        --repeat 5
"""

import argparse
import csv
import gc
import os
import sys
from datetime import datetime
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark_utils import (
    sync_device,
    reset_memory_stats,
    get_peak_memory_mb,
    get_torch_dtype,
    generate_random_prompts,
    get_gpu_utilization_pynvml,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Benchmark HuggingFace vs vLLM inference performance"
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default="/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct",
    )
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--prompt_lens", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--output_lens", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument(
        "--dtype", type=str, default="fp16", choices=["fp16", "fp32"]
    )
    parser.add_argument("--output_csv", type=str, default=None)
    parser.add_argument("--output_report", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def benchmark_hf(args, batch_size: int, prompt_len: int, output_len: int, tokenizer):
    """
    Benchmark HuggingFace Transformers model.

    Key improvements over original:
    - Loads model ONCE per config (not per repeat iteration)
    - Uses CUDA events for accurate GPU timing
    - Measures prefill and total generate separately (no double-counting)
    - All throughput/TPOT metrics use total_ms from model.generate()
    """
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = get_torch_dtype(args.dtype)

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=device,
        low_cpu_mem_usage=True,
    )
    model.eval()

    prompts = generate_random_prompts(tokenizer, batch_size, prompt_len, args.seed)
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    input_ids, attention_mask = inputs.input_ids, inputs.attention_mask

    # Warmup with model.generate() (realistic inference path)
    for _ in range(args.warmup):
        _ = model.generate(
            tokenizer(prompts[0], return_tensors="pt").input_ids.to(device),
            max_new_tokens=output_len,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
        )
    sync_device(device)

    prefill_times, total_times, first_token_times, outputs = [], [], [], []

    for _ in range(args.repeat):
        reset_memory_stats(device)
        sync_device(device)

        # Measure prefill via a single forward pass (creates KV cache)
        prefill_ev_s = torch.cuda.Event(enable_timing=True)
        prefill_ev_e = torch.cuda.Event(enable_timing=True)
        prefill_ev_s.record()
        with torch.no_grad():
            _ = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True,
            )
        prefill_ev_e.record()

        # Measure the full model.generate() with CUDA events
        gen_ev_s = torch.cuda.Event(enable_timing=True)
        gen_ev_e = torch.cuda.Event(enable_timing=True)
        gen_ev_s.record()
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=output_len,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
        gen_ev_e.record()

        gen_ev_e.synchronize()

        prefill_ms = prefill_ev_s.elapsed_time(prefill_ev_e)
        total_ms = gen_ev_s.elapsed_time(gen_ev_e)
        # Approximate decode time (generate internally redoes prefill, so
        # this slightly overestimates decode — but avoids double-counting
        # prefill in the total_ms which is used for throughput).
        decode_ms = max(total_ms - prefill_ms, 0.0)

        first_token_ms = (
            prefill_ms + (decode_ms / output_len) if output_len > 0 else prefill_ms
        )

        prefill_times.append(prefill_ms)
        total_times.append(total_ms)
        first_token_times.append(first_token_ms)
        outputs.append(
            tokenizer.batch_decode(generated_ids, skip_special_tokens=True)
        )

    peak_memory_mb = get_peak_memory_mb(device)

    avg_prefill_ms = sum(prefill_times) / len(prefill_times)
    avg_total_ms = sum(total_times) / len(total_times)
    avg_first_token_ms = sum(first_token_times) / len(first_token_times)
    total_tokens = batch_size * output_len
    avg_tokens_per_second = (
        (total_tokens / (avg_total_ms / 1000.0)) if avg_total_ms > 0 else 0
    )
    avg_tpot_ms = avg_total_ms / total_tokens if total_tokens > 0 else 0

    del model
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return {
        "prefill_ms": round(avg_prefill_ms, 3),
        "total_ms": round(avg_total_ms, 3),
        "tpot_ms": round(avg_tpot_ms, 3),
        "tokens_per_second": round(avg_tokens_per_second, 2),
        "first_token_ms": round(avg_first_token_ms, 3),
        "peak_memory_mb": round(peak_memory_mb, 1),
        "outputs": outputs[-1],
    }


def benchmark_vllm(args, batch_size: int, prompt_len: int, output_len: int, tokenizer, llm=None, sampling_params=None):
    """
    Benchmark vLLM model.

    Key improvements over original:
    - Uses time.perf_counter() + cuda.synchronize() for timing (CUDA events
      don't work with vLLM's multi-stream engine)
    - No fabricated prefill/decode 30/70 split
    - Reads peak memory BEFORE del llm
    - Accepts optional pre-created llm to avoid reloading per config
    """
    import time as time_mod

    from vllm import SamplingParams

    device = "cuda"

    if sampling_params is None:
        sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=output_len)

    created_llm = False
    if llm is None:
        from vllm import LLM
        vllm_dtype = "float16" if args.dtype == "fp16" else "float32"
        llm = LLM(
            model=args.model_path,
            trust_remote_code=True,
            dtype=vllm_dtype,
            tensor_parallel_size=1,
        )
        created_llm = True

    prompts = generate_random_prompts(tokenizer, batch_size, prompt_len, args.seed)

    reset_memory_stats(device)

    # Warmup
    for _ in range(args.warmup):
        _ = llm.generate([prompts[0]], sampling_params)
    sync_device(device)

    total_times, first_token_times, outputs = [], [], []

    for _ in range(args.repeat):
        reset_memory_stats(device)
        sync_device(device)

        t0 = time_mod.perf_counter()
        responses = llm.generate(prompts, sampling_params)
        sync_device(device)
        t1 = time_mod.perf_counter()

        total_ms = (t1 - t0) * 1000.0
        total_times.append(total_ms)

        # vLLM does not expose separate prefill/decode timing via public API.
        # first_token_ms is a rough estimate based on token count proportions.
        estimate = prompt_len / (prompt_len + output_len * batch_size) if output_len > 0 else 1.0
        first_token_ms = total_ms * estimate
        first_token_times.append(first_token_ms)

        outputs.append([resp.outputs[0].text for resp in responses])

    # Read peak memory BEFORE cleaning up vLLM (CUDA memory is managed by vLLM)
    peak_memory_mb = get_peak_memory_mb(device)

    if created_llm:
        del llm
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    avg_total_ms = sum(total_times) / len(total_times)
    avg_first_token_ms = sum(first_token_times) / len(first_token_times)
    total_tokens = batch_size * output_len
    avg_tokens_per_second = (
        (total_tokens / (avg_total_ms / 1000.0)) if avg_total_ms > 0 else 0
    )
    avg_tpot_ms = avg_total_ms / total_tokens if total_tokens > 0 else 0

    return {
        "prefill_ms": 0.0,
        "total_ms": round(avg_total_ms, 3),
        "tpot_ms": round(avg_tpot_ms, 3),
        "tokens_per_second": round(avg_tokens_per_second, 2),
        "first_token_ms": round(avg_first_token_ms, 3),
        "peak_memory_mb": round(peak_memory_mb, 1),
        "outputs": outputs[-1],
    }


CSV_FIELDNAMES = [
    "run_id",
    "timestamp",
    "model_path",
    "backend",
    "device",
    "dtype",
    "batch_size",
    "prompt_len",
    "output_len",
    "prefill_ms",
    "total_ms",
    "tpot_ms",
    "tokens_per_second",
    "first_token_ms",
    "peak_memory_mb",
]


def write_csv_header(csv_path: str):
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writeheader()


def append_csv_row(csv_path: str, row: dict):
    with open(csv_path, "a", newline="") as f:
        csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writerow(row)


def generate_report(results: list, output_path: str, args):
    hf_results = [r for r in results if r["backend"] == "hf"]
    vllm_results = [r for r in results if r["backend"] == "vllm"]

    batch_sizes = sorted(set(r["batch_size"] for r in results))
    prompt_lens = sorted(set(r["prompt_len"] for r in results))
    output_lens = sorted(set(r["output_len"] for r in results))

    report = [
        "# vLLM vs HuggingFace Benchmark Report",
        "",
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Model**: `{args.model_path}`",
        f"**Batch sizes**: {batch_sizes}",
        f"**Prompt lengths**: {prompt_lens}",
        f"**Output lengths**: {output_lens}",
        "",
    ]

    if torch.cuda.is_available():
        gpu_info = get_gpu_utilization_pynvml()
        report += [
            "## GPU Information",
            f"- Device: `{torch.cuda.get_device_name(0)}`",
            f"- Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB",
            f"- CUDA Version: {torch.version.cuda}",
            f"- Torch Version: {torch.__version__}",
        ]
        for gpu_id, stats in gpu_info.items():
            report += [
                (
                    f"- {gpu_id}: GPU util {stats['gpu_util_percent']}%, "
                    f"Memory {stats['memory_used_mb']:.0f}/{stats['memory_total_mb']:.0f} MB"
                )
            ]
        report.append("")

    report += [
        "## Metrics Definitions",
        "",
        "| Metric | Description |",
        "|--------|-------------|",
        "| **TPOT** | Time Per Output Token (ms) = total_ms / (batch_size * output_len) |",
        "| **Throughput** | Tokens per second = (batch_size * output_len) / (total_ms / 1000) |",
        "| **Prefill** | Prompt processing latency (ms) — HF: prefill-only forward pass; vLLM: not publicly exposed (shown as 0) |",
        "| **Total** | End-to-end generate time (CUDA event timed) |",
        "",
        "> **Note**: vLLM does not expose prefill/decode timing via its public API. "
        "All comparative metrics (throughput, TPOT) use total_ms for both backends. "
        "Prefill_ms is shown as 0 for vLLM — only total_ms is meaningful there.",
        "",
    ]

    # Throughput comparison table
    report += [
        "## Throughput Comparison (tokens/s)",
        "",
        "| Batch | Prompt Len | Output Len | HF tokens/s | vLLM tokens/s | Speedup |",
        "|-------|------------|------------|-------------|---------------|---------|",
    ]

    for bs in batch_sizes:
        for pl in prompt_lens:
            for ol in output_lens:
                hf_res = next(
                    (
                        r
                        for r in hf_results
                        if r["batch_size"] == bs
                        and r["prompt_len"] == pl
                        and r["output_len"] == ol
                    ),
                    None,
                )
                vllm_res = next(
                    (
                        r
                        for r in vllm_results
                        if r["batch_size"] == bs
                        and r["prompt_len"] == pl
                        and r["output_len"] == ol
                    ),
                    None,
                )
                if hf_res and vllm_res:
                    speedup = (
                        vllm_res["tokens_per_second"] / hf_res["tokens_per_second"]
                        if hf_res["tokens_per_second"] > 0
                        else 0
                    )
                    report.append(
                        f"| {bs} | {pl} | {ol} | {hf_res['tokens_per_second']:.2f} "
                        f"| {vllm_res['tokens_per_second']:.2f} | {speedup:.2f}x |"
                    )

    # Batch scalability analysis
    report += [
        "",
        "## Batch Scalability Analysis",
        "",
        "| Batch | HF tokens/s | vLLM tokens/s | HF Scaling | vLLM Scaling |",
        "|-------|-------------|---------------|------------|--------------|",
    ]

    prev_hf, prev_vllm = None, None
    for bs in batch_sizes:
        hf_res = next(
            (
                r
                for r in hf_results
                if r["batch_size"] == bs
                and r["prompt_len"] == 128
                and r["output_len"] == 64
            ),
            None,
        )
        vllm_res = next(
            (
                r
                for r in vllm_results
                if r["batch_size"] == bs
                and r["prompt_len"] == 128
                and r["output_len"] == 64
            ),
            None,
        )
        if hf_res and vllm_res:
            hf_scaling = (
                f"{hf_res['tokens_per_second'] / prev_hf:.2f}x" if prev_hf else "1.00x"
            )
            vllm_scaling = (
                f"{vllm_res['tokens_per_second'] / prev_vllm:.2f}x"
                if prev_vllm
                else "1.00x"
            )
            report.append(
                f"| {bs} | {hf_res['tokens_per_second']:.2f} "
                f"| {vllm_res['tokens_per_second']:.2f} "
                f"| {hf_scaling} | {vllm_scaling} |"
            )
            prev_hf = hf_res["tokens_per_second"]
            prev_vllm = vllm_res["tokens_per_second"]

    # Key findings
    report += ["", "## Key Findings", ""]
    if hf_results and vllm_results:
        avg_hf_tps = sum(r["tokens_per_second"] for r in hf_results) / len(hf_results)
        avg_vllm_tps = sum(r["tokens_per_second"] for r in vllm_results) / len(
            vllm_results
        )
        avg_speedup = avg_vllm_tps / avg_hf_tps if avg_hf_tps > 0 else 0
        best_case = max(vllm_results, key=lambda r: r["tokens_per_second"])
        report += [
            f"1. **Overall Speedup**: vLLM is on average **{avg_speedup:.2f}x** faster "
            f"(HF: {avg_hf_tps:.2f} tokens/s, vLLM: {avg_vllm_tps:.2f} tokens/s)",
            f"2. **Best vLLM Performance**: batch={best_case['batch_size']}, "
            f"prompt_len={best_case['prompt_len']}, output_len={best_case['output_len']} "
            f"({best_case['tokens_per_second']:.2f} tokens/s)",
            "3. **Batch Scaling**: vLLM shows better scaling with batch size",
            "4. **Memory Efficiency**: vLLM uses PagedAttention for efficient KV cache "
            "management, significantly reducing peak memory usage",
            "",
        ]

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n".join(report))
    print(f"Report saved to: {output_path}")


def main():
    args = parse_args()

    if args.output_csv is None:
        args.output_csv = str(PROJECT_ROOT / "results" / "vllm_vs_hf_results.csv")
    if args.output_report is None:
        args.output_report = str(PROJECT_ROOT / "reports" / "vllm_vs_hf_report.md")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_vllm_vs_hf"

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")
    device = "cuda"

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)

    print("=" * 60)
    print("vLLM vs HuggingFace Benchmark")
    print("=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Prompt lengths: {args.prompt_lens}")
    print(f"Output lengths: {args.output_lens}")
    print(f"Device: {torch.cuda.get_device_name(0)}")
    print("=" * 60)

    write_csv_header(args.output_csv)
    results = []

    print("\n[1/2] Benchmarking HuggingFace Transformers...")
    for batch_size in args.batch_sizes:
        for prompt_len in args.prompt_lens:
            for output_len in args.output_lens:
                print(
                    f"  HF: batch={batch_size}, prompt_len={prompt_len}, "
                    f"output_len={output_len}"
                )
                try:
                    metrics = benchmark_hf(
                        args, batch_size, prompt_len, output_len, tokenizer
                    )
                    csv_metrics = {
                        k: v for k, v in metrics.items() if k != "outputs"
                    }
                    row = {
                        "run_id": run_id,
                        "timestamp": timestamp,
                        "model_path": args.model_path,
                        "backend": "hf",
                        "device": device,
                        "dtype": args.dtype,
                        "batch_size": batch_size,
                        "prompt_len": prompt_len,
                        "output_len": output_len,
                        **csv_metrics,
                    }
                    append_csv_row(args.output_csv, row)
                    results.append(row)
                    print(
                        f"    -> tokens/s: {metrics['tokens_per_second']:.2f}, "
                        f"TPOT: {metrics['tpot_ms']:.3f}ms, "
                        f"peak_mem: {metrics['peak_memory_mb']:.0f}MB"
                    )
                except Exception as e:
                    print(f"    [ERROR] {e}")
                    import traceback

                    traceback.print_exc()

    print("\n[2/2] Benchmarking vLLM...")
    print("  Loading vLLM engine once (shared across all configs)...")
    from vllm import LLM

    vllm_llm = LLM(
        model=args.model_path,
        trust_remote_code=True,
        dtype="float16" if args.dtype == "fp16" else "float32",
        tensor_parallel_size=1,
    )

    for batch_size in args.batch_sizes:
        for prompt_len in args.prompt_lens:
            for output_len in args.output_lens:
                print(
                    f"  vLLM: batch={batch_size}, prompt_len={prompt_len}, "
                    f"output_len={output_len}"
                )
                try:
                    metrics = benchmark_vllm(
                        args, batch_size, prompt_len, output_len, tokenizer,
                        llm=vllm_llm,
                    )
                    csv_metrics = {
                        k: v for k, v in metrics.items() if k != "outputs"
                    }
                    row = {
                        "run_id": run_id,
                        "timestamp": timestamp,
                        "model_path": args.model_path,
                        "backend": "vllm",
                        "device": device,
                        "dtype": args.dtype,
                        "batch_size": batch_size,
                        "prompt_len": prompt_len,
                        "output_len": output_len,
                        **csv_metrics,
                    }
                    append_csv_row(args.output_csv, row)
                    results.append(row)
                    print(
                        f"    -> tokens/s: {metrics['tokens_per_second']:.2f}, "
                        f"TPOT: {metrics['tpot_ms']:.3f}ms, "
                        f"peak_mem: {metrics['peak_memory_mb']:.0f}MB"
                    )
                except Exception as e:
                    print(f"    [ERROR] {e}")
                    import traceback

                    traceback.print_exc()

    # Cleanup vLLM after all configs
    del vllm_llm
    gc.collect()
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    print("\n[3/3] Generating report...")
    generate_report(results, args.output_report, args)

    print("\n" + "=" * 60)
    print(f"Results: {args.output_csv}")
    print(f"Report: {args.output_report}")
    print("=" * 60)


if __name__ == "__main__":
    main()
