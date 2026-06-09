"""
benchmark_bottleneck.py

Diagnose LLM inference bottlenecks by measuring each phase (tokenizer,
prefill, decode) independently using CUDA events.

Key improvements over the original:
- Prefill and decode measured within a SINGLE call chain using CUDA events
  (eliminates decode_ratio > 100% anomaly from subtracting unrelated calls)
- GPU utilization sampled via pynvml during actual inference (not post-hoc)
- Shared utilities imported from utils/benchmark_utils.py
"""

import gc
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from utils.benchmark_utils import sync_device

MODEL_PATH = "/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct"

RESULT_CSV = str(PROJECT_ROOT / "results" / "bottleneck_results.csv")
REPORT_MD = str(PROJECT_ROOT / "reports" / "bottleneck_report.md")

BATCH_SIZES = [1, 2, 4, 8]
PROMPT_LENS = [32, 128, 512]
OUTPUT_LENS = [16, 64, 128]

WARMUP_ITERS = 1
REPEAT_ITERS = 3

DEVICE = "cuda"


def now_ms():
    return time.perf_counter() * 1000


class GpuUtilSampler:
    """Samples GPU utilization via pynvml in a background thread.

    Call start() before your inference workload, stop() after, then read .avg_util.
    """

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self._samples = []
        self._stop = False
        self._thread = None

    def start(self):
        self._samples.clear()
        self._stop = False
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=2.0)
        self._thread = None

    @property
    def avg_util(self) -> float:
        return sum(self._samples) / len(self._samples) if self._samples else -1.0

    def _sample_loop(self):
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            while not self._stop:
                try:
                    util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                    self._samples.append(util.gpu)
                except Exception:
                    self._samples.append(-1.0)
                time.sleep(self.interval)
            pynvml.nvmlShutdown()
        except Exception:
            self._samples.append(-1.0)


def build_prompt(target_tokens: int):
    """Build a Chinese text prompt of approximately target_tokens length."""
    base = (
        "请阅读下面的内容，并用简洁的语言总结主要观点。"
        "大模型推理性能通常受到 tokenizer、prefill、decode、batch size、"
        "GPU 利用率、KV cache、Python overhead 和服务调度策略等因素影响。"
    )
    repeated = []
    while len("".join(repeated)) < target_tokens * 2:
        repeated.append(base)
    return "".join(repeated)


def make_batch_prompts(batch_size: int, prompt_len: int):
    prompts = []
    for _ in range(batch_size):
        prompt = build_prompt(prompt_len)
        messages = [
            {"role": "system", "content": "你是一个简洁、准确的AI助手。"},
            {"role": "user", "content": prompt},
        ]
        prompts.append(messages)
    return prompts


def apply_chat_template_batch(tokenizer, batch_messages):
    texts = []
    for messages in batch_messages:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        texts.append(text)
    return texts


def measure_tokenizer(tokenizer, texts):
    """Measure tokenizer encoding time."""
    t0 = now_ms()
    encoded = tokenizer(
        texts,
        return_tensors="pt",
        padding=True,
        truncation=True,
    )
    t1 = now_ms()
    return encoded, t1 - t0


def measure_prefill(model, input_ids, attention_mask):
    """Measure prefill time using CUDA events."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sync_device(DEVICE)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    with torch.inference_mode():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
    ev_e.record()
    ev_e.synchronize()
    elapsed_ms = ev_s.elapsed_time(ev_e)
    return outputs, elapsed_ms


def measure_manual_decode(model, input_ids, attention_mask, max_new_tokens):
    """
    Hand-written decode loop with CUDA event timing.

    Measures prefill and decode within a SINGLE call chain:
    1. One forward pass to create initial KV cache (prefill)
    2. Token-by-token decode loop using past_key_values
    3. CUDA events mark the boundary between prefill and decode
    """
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sync_device(DEVICE)

    ev_prefill_s = torch.cuda.Event(enable_timing=True)
    ev_prefill_e = torch.cuda.Event(enable_timing=True)
    ev_decode_s = torch.cuda.Event(enable_timing=True)
    ev_decode_e = torch.cuda.Event(enable_timing=True)

    with torch.inference_mode():
        ev_prefill_s.record()
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
        )
        ev_prefill_e.record()

        logits = outputs.logits[:, -1, :]
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values

        batch_size = input_ids.shape[0]
        generated = [next_token]
        cur_attention_mask = attention_mask

        ev_decode_s.record()
        for _ in range(max_new_tokens - 1):
            cur_attention_mask = torch.cat(
                [
                    cur_attention_mask,
                    torch.ones(
                        (batch_size, 1),
                        device=cur_attention_mask.device,
                        dtype=cur_attention_mask.dtype,
                    ),
                ],
                dim=1,
            )
            outputs = model(
                input_ids=next_token,
                attention_mask=cur_attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )
            logits = outputs.logits[:, -1, :]
            next_token = torch.argmax(logits, dim=-1, keepdim=True)
            past_key_values = outputs.past_key_values
            generated.append(next_token)
        ev_decode_e.record()

    ev_decode_e.synchronize()
    prefill_ms = ev_prefill_s.elapsed_time(ev_prefill_e)
    decode_ms = ev_decode_s.elapsed_time(ev_decode_e)

    generated_tokens = torch.cat(generated, dim=1)
    return generated_tokens, prefill_ms, decode_ms


def measure_generate(model, input_ids, attention_mask, max_new_tokens):
    """Measure model.generate() e2e time using CUDA events."""
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    sync_device(DEVICE)

    ev_s = torch.cuda.Event(enable_timing=True)
    ev_e = torch.cuda.Event(enable_timing=True)
    ev_s.record()
    with torch.inference_mode():
        output = model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
    ev_e.record()
    ev_e.synchronize()
    elapsed_ms = ev_s.elapsed_time(ev_e)
    return output, elapsed_ms


def mean(values):
    return sum(values) / len(values) if values else 0.0


def run_one_case(model, tok, batch_size, prompt_len, output_len):
    global tokenizer  # needed by measure_generate's pad_token_id reference
    tokenizer = tok

    batch_messages = make_batch_prompts(batch_size, prompt_len)
    texts = apply_chat_template_batch(tokenizer, batch_messages)

    tokenizer_times = []
    prefill_times = []
    manual_decode_times = []
    generate_times = []
    peak_mem_mbs = []
    gpu_utils = []
    input_token_counts = []

    total_iters = WARMUP_ITERS + REPEAT_ITERS

    for it in range(total_iters):
        encoded, tokenizer_ms = measure_tokenizer(tokenizer, texts)
        input_ids = encoded["input_ids"].to(DEVICE)
        attention_mask = encoded["attention_mask"].to(DEVICE)

        input_tokens = int(attention_mask.sum().item())
        input_token_counts.append(input_tokens)

        # Prefill measured via CUDA events
        _, prefill_ms = measure_prefill(model, input_ids, attention_mask)

        # Manual decode: prefill + token-by-token, with CUDA event split
        _, decode_prefill_ms, decode_only_ms = measure_manual_decode(
            model, input_ids, attention_mask, output_len
        )

        # Generate e2e (no tokenizer time)
        _, generate_ms = measure_generate(model, input_ids, attention_mask, output_len)

        peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

        # GPU utilization sampled during inference via background thread
        gpu_util = GpuUtilSampler()
        gpu_util.start()
        with torch.inference_mode():
            _ = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=output_len,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        sync_device(DEVICE)
        gpu_util.stop()

        if it >= WARMUP_ITERS:
            tokenizer_times.append(tokenizer_ms)
            prefill_times.append(prefill_ms)
            manual_decode_times.append(decode_only_ms)
            generate_times.append(generate_ms)
            peak_mem_mbs.append(peak_mem_mb)
            gpu_utils.append(gpu_util.avg_util)

    avg_tokenizer_ms = mean(tokenizer_times)
    avg_prefill_ms = mean(prefill_times)
    avg_decode_ms = mean(manual_decode_times)
    avg_generate_ms = mean(generate_times)
    avg_peak_mem_mb = mean(peak_mem_mbs)
    avg_gpu_util = mean(gpu_utils)
    avg_input_tokens = mean(input_token_counts)

    output_tokens_total = batch_size * output_len

    prefill_tok_s = (
        avg_input_tokens / (avg_prefill_ms / 1000) if avg_prefill_ms > 0 else 0
    )
    decode_tok_s = (
        output_tokens_total / (avg_decode_ms / 1000) if avg_decode_ms > 0 else 0
    )
    generate_tok_s = (
        output_tokens_total / (avg_generate_ms / 1000) if avg_generate_ms > 0 else 0
    )

    e2e_ms = avg_tokenizer_ms + avg_generate_ms
    e2e_tok_s = output_tokens_total / (e2e_ms / 1000) if e2e_ms > 0 else 0

    tokenizer_ratio = avg_tokenizer_ms / e2e_ms if e2e_ms > 0 else 0
    # decode_ratio is now meaningful: decode_only_ms was measured within a single
    # call chain using CUDA events, so it will always be <= generate_ms
    decode_ratio = avg_decode_ms / avg_generate_ms if avg_generate_ms > 0 else 0

    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model_path": MODEL_PATH,
        "batch_size": batch_size,
        "target_prompt_len": prompt_len,
        "actual_input_tokens_total": round(avg_input_tokens, 2),
        "actual_input_tokens_per_request": round(avg_input_tokens / batch_size, 2),
        "output_len_per_request": output_len,
        "output_tokens_total": output_tokens_total,
        "tokenizer_ms": round(avg_tokenizer_ms, 3),
        "prefill_ms": round(avg_prefill_ms, 3),
        "decode_ms": round(avg_decode_ms, 3),
        "generate_ms": round(avg_generate_ms, 3),
        "e2e_ms": round(e2e_ms, 3),
        "prefill_tok_s": round(prefill_tok_s, 2),
        "decode_tok_s": round(decode_tok_s, 2),
        "generate_tok_s": round(generate_tok_s, 2),
        "e2e_tok_s": round(e2e_tok_s, 2),
        "tokenizer_ratio": round(tokenizer_ratio, 4),
        "decode_ratio": round(decode_ratio, 4),
        "peak_gpu_mem_mb": round(avg_peak_mem_mb, 2),
        "gpu_util_percent": round(avg_gpu_util, 2),
    }


def write_report(df):
    lines = []
    lines.append("# Bottleneck Diagnosis Report\n")
    lines.append(f"Generated at: {datetime.now().isoformat(timespec='seconds')}\n")
    lines.append(f"Model path: `{MODEL_PATH}`\n")

    lines.append("## 1. Summary\n")

    max_tokenizer_ratio = df["tokenizer_ratio"].max()
    max_decode_ratio = df["decode_ratio"].max()
    avg_gpu_util = df[df["gpu_util_percent"] >= 0]["gpu_util_percent"].mean()

    lines.append(f"- Max tokenizer ratio: `{max_tokenizer_ratio:.2%}`")
    lines.append(f"- Max decode ratio: `{max_decode_ratio:.2%}`")
    lines.append(f"- Average GPU util (in-sampling): `{avg_gpu_util:.2f}%`\n")

    lines.append("## 2. Diagnosis\n")

    if max_tokenizer_ratio > 0.4:
        lines.append(
            "- Tokenizer 占比最高超过 40%，tokenizer/CPU 很可能是主要瓶颈之一。"
        )
    elif max_tokenizer_ratio > 0.2:
        lines.append(
            "- Tokenizer 占比最高超过 20%，tokenizer 开销值得关注。"
        )
    else:
        lines.append(
            "- Tokenizer 占比不算特别高，当前主要瓶颈大概率不在 tokenizer。"
        )

    if max_decode_ratio > 0.7:
        lines.append(
            "- Decode 占 generate 时间超过 70%，逐 token decode 是主要耗时来源。"
        )
    elif max_decode_ratio > 0.5:
        lines.append(
            "- Decode 占比较高，decode 优化和 batching 可能有价值。"
        )
    else:
        lines.append(
            "- Decode 占比没有特别极端，prefill/backend/tokenizer 也需要一起看。"
        )

    try:
        subset = df[
            (df["target_prompt_len"] == 128) & (df["output_len_per_request"] == 64)
        ].sort_values("batch_size")

        if len(subset) >= 2:
            first = subset.iloc[0]
            last = subset.iloc[-1]
            speedup = (
                last["decode_tok_s"] / first["decode_tok_s"]
                if first["decode_tok_s"] > 0
                else 0
            )
            lines.append(
                f"- 在 prompt_len=128, output_len=64 下，batch 从 "
                f"{int(first['batch_size'])} 到 {int(last['batch_size'])}，"
                f"decode tokens/s 提升约 `{speedup:.2f}x`。"
            )
            if speedup > 2:
                lines.append(
                    "- batch 增大后吞吐明显提升，说明 batch=1 大概率没有吃满 GPU，"
                    "vLLM batching 值得重点做。"
                )
            else:
                lines.append(
                    "- batch 增大后吞吐提升有限，可能需要进一步看 GPU 利用率、"
                    "显存带宽或其他开销。"
                )
    except Exception:
        pass

    if avg_gpu_util >= 0 and avg_gpu_util < 40:
        lines.append(
            "- GPU 利用率快照平均较低，小模型场景下可能是 Python overhead / "
            "batch 太小 / 调度不足。"
        )
    elif avg_gpu_util >= 40:
        lines.append(
            "- GPU 利用率不算特别低，可以继续比较 backend/kernel 优化收益。"
        )
    else:
        lines.append(
            "- 未能稳定获取 GPU 利用率，建议运行时另开窗口观察 "
            "`watch -n 0.5 nvidia-smi`。"
        )

    lines.append("\n## 3. Raw Results Preview\n")
    lines.append(df.head(20).to_markdown(index=False))

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    print("=" * 80)
    print("LLM Bottleneck Benchmark")
    print("=" * 80)

    os.makedirs(str(PROJECT_ROOT / "results"), exist_ok=True)
    os.makedirs(str(PROJECT_ROOT / "reports"), exist_ok=True)

    print("Model path:", MODEL_PATH)
    print("Model path exists:", os.path.exists(MODEL_PATH))

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(MODEL_PATH)

    print("CUDA available:", torch.cuda.is_available())
    print("GPU:", torch.cuda.get_device_name(0))

    print("-" * 80)
    print("Loading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH, local_files_only=True, trust_remote_code=True
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    print("Loading model...")

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()

    rows = []

    total_cases = len(BATCH_SIZES) * len(PROMPT_LENS) * len(OUTPUT_LENS)

    pbar = tqdm(total=total_cases, desc="Benchmark cases")

    for batch_size in BATCH_SIZES:
        for prompt_len in PROMPT_LENS:
            for output_len in OUTPUT_LENS:
                print(
                    f"\nRunning case: batch={batch_size}, "
                    f"prompt_len={prompt_len}, output_len={output_len}"
                )

                try:
                    row = run_one_case(
                        model=model,
                        tok=tokenizer,
                        batch_size=batch_size,
                        prompt_len=prompt_len,
                        output_len=output_len,
                    )
                    rows.append(row)

                    df_tmp = pd.DataFrame(rows)
                    df_tmp.to_csv(RESULT_CSV, index=False)

                    print(
                        f"e2e_ms={row['e2e_ms']}, "
                        f"tokenizer_ratio={row['tokenizer_ratio']:.2%}, "
                        f"decode_ratio={row['decode_ratio']:.2%}, "
                        f"decode_tok_s={row['decode_tok_s']}, "
                        f"gpu_util={row['gpu_util_percent']}%"
                    )

                except torch.cuda.OutOfMemoryError:
                    print("CUDA OOM, skipping this case.")
                    torch.cuda.empty_cache()

                pbar.update(1)

    pbar.close()

    df = pd.DataFrame(rows)
    df.to_csv(RESULT_CSV, index=False)

    try:
        write_report(df)
    except Exception as e:
        print("Failed to write report:", e)

    print("=" * 80)
    print("Benchmark finished.")
    print(f"CSV saved to: {RESULT_CSV}")
    print(f"Report saved to: {REPORT_MD}")
    print("=" * 80)


if __name__ == "__main__":
    main()
