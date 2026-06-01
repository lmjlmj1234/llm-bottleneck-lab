import os
import time
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM


# 如果你是在 WSL Ubuntu 里访问 Windows E 盘，用这个路径
MODEL_PATH = "/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct"

# 如果你是原生 Ubuntu，并且模型不在 /mnt/e，需要改成你的真实 Linux 路径
# MODEL_PATH = "/home/your_name/models/Qwen2.5-0.5B-Instruct"


def main():
    print("=" * 80)
    print("Smoke Test: Local Qwen2.5-0.5B-Instruct GPU Inference")
    print("=" * 80)

    print(f"Model path: {MODEL_PATH}")
    print(f"Model path exists: {os.path.exists(MODEL_PATH)}")

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model path does not exist: {MODEL_PATH}\n"
            "If you are using WSL, Windows path E:\\xxx should be /mnt/e/xxx"
        )

    print("-" * 80)
    print("Checking CUDA...")
    print("torch version:", torch.__version__)
    print("cuda available:", torch.cuda.is_available())

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. Please check PyTorch CUDA installation.")

    print("GPU name:", torch.cuda.get_device_name(0))
    print("CUDA device count:", torch.cuda.device_count())

    device = "cuda"

    print("-" * 80)
    print("Loading tokenizer...")

    t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )
    t1 = time.perf_counter()

    print(f"Tokenizer loaded in {t1 - t0:.2f} seconds")

    # Qwen 一般有 eos_token，但有些 batch 场景需要 pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("-" * 80)
    print("Loading model...")

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map="cuda",
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()
    t1 = time.perf_counter()

    print(f"Model loaded in {t1 - t0:.2f} seconds")

    print("-" * 80)
    print("Running inference...")

    prompt = "请用一句话解释什么是大模型推理瓶颈。"

    messages = [
        {"role": "system", "content": "你是一个简洁、准确的AI助手。"},
        {"role": "user", "content": prompt},
    ]

    # Qwen Instruct 模型建议使用 chat_template
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        text,
        return_tensors="pt",
    ).to(device)

    input_tokens = inputs["input_ids"].shape[-1]
    print(f"Input tokens: {input_tokens}")

    # 清理显存统计
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # warmup，第一次通常不准
    with torch.inference_mode():
        _ = model.generate(
            **inputs,
            max_new_tokens=16,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()

    # 正式测试
    t0 = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=64,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.cuda.synchronize()
    t1 = time.perf_counter()

    output_tokens = output.shape[-1] - input_tokens
    elapsed = t1 - t0
    tok_per_sec = output_tokens / elapsed

    peak_mem_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    print("-" * 80)
    print("Generated text:")
    print(decoded)

    print("-" * 80)
    print("Metrics:")
    print(f"Generated tokens: {output_tokens}")
    print(f"Elapsed time: {elapsed:.4f} seconds")
    print(f"Output tokens/s: {tok_per_sec:.2f}")
    print(f"Peak GPU memory allocated: {peak_mem_mb:.2f} MB")

    print("=" * 80)
    print("Smoke test finished successfully.")
    print("=" * 80)


if __name__ == "__main__":
    main()
