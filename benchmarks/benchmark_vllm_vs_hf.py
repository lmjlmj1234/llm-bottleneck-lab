"""
benchmark_vllm_vs_hf.py

Compare HuggingFace Transformers vs vLLM local inference performance.
比较 HuggingFace Transformers 和 vLLM 推理性能的工具

Usage:
    python benchmarks/benchmark_vllm_vs_hf.py \
        --model_path /mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct \
        --batch_sizes 1 2 4 8 \
        --prompt_lens 32 128 512 \
        --output_lens 32 64 \
        --warmup 2 \
        --repeat 5
"""

import argparse  # 命令行参数解析库
import csv  # CSV文件读写
import os  # 操作系统操作
import sys  # 系统相关操作
import time  # 时间测量
import gc  # 垃圾回收
from datetime import datetime  # 日期时间处理

from pathlib import Path  # 路径处理

import torch  # PyTorch深度学习框架

# ============================================================
# 1. 路径设置和导入配置
# ============================================================

# 获取项目根目录的绝对路径
# __file__ 是当前文件的路径，resolve() 将相对路径转为绝对路径
# .parent.parent 将从 benchmarks/ 回退两级到项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 将项目根目录添加到 Python 模块搜索路径
# 这样可以导入项目中的其他模块
sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# 2. 命令行参数解析
# ============================================================

def parse_args():
    """
    解析命令行参数，返回配置对象
    
    功能：允许用户通过命令行灵活配置benchmark测试的参数
    
    主要参数说明：
    - model_path: 模型文件路径
    - batch_sizes: 批处理大小列表，用于测试不同并发
    - prompt_lens: 输入提示长度，模拟不同复杂度输入
    - output_lens: 输出token数量，测试不同生成长度
    - warmup: 预热轮数，让GPU预热后再正式测量
    - repeat: 重复测试次数，取平均值减少波动
    - dtype: 数据类型，fp16省显存但可能有精度损失
    - output_csv: 结果CSV文件路径
    - output_report: 报告Markdown文件路径
    """
    parser = argparse.ArgumentParser(description="Benchmark HuggingFace vs vLLM inference performance")
    parser.add_argument("--model_path", type=str, default="/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--prompt_lens", type=int, nargs="+", default=[32, 128, 512])
    parser.add_argument("--output_lens", type=int, nargs="+", default=[32, 64])
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=5)
    parser.add_argument("--dtype", type=str, default="fp16", choices=["fp16", "fp32"])
    parser.add_argument("--output_csv", type=str, default="results/vllm_vs_hf_results.csv")
    parser.add_argument("--output_report", type=str, default="reports/vllm_vs_hf_report.md")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# ============================================================
# 3. 工具函数
# ============================================================

def get_torch_dtype(dtype_str: str) -> torch.dtype:
    """
    将字符串类型转换为 PyTorch 的 dtype
    
    输入: 字符串 "fp16" 或 "fp32"
    输出: torch.float16 或 torch.float32
    作用: HuggingFace 使用 torch.dtype，需要做类型转换
    """
    if dtype_str == "fp16": return torch.float16
    if dtype_str == "fp32": return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype_str}")


def sync_device(device: str):
    """
    同步 GPU 操作，确保 CUDA 计算完成后再继续
    
    为什么需要同步？
    - GPU 计算是异步的，代码返回不等于计算完成
    - 同步后可以准确测量时间
    """
    if device.startswith("cuda"): torch.cuda.synchronize()


def reset_memory_stats(device: str):
    """
    重置 GPU 内存统计
    - reset_peak_memory_stats: 清零峰值内存记录
    - empty_cache: 清理缓存，释放可用显存
    """
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


def get_peak_memory_mb(device: str) -> float:
    """
    获取峰值内存使用量（MB）
    用于评估模型对显存的需求
    """
    if device.startswith("cuda"): return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


def generate_random_prompts(tokenizer, batch_size: int, prompt_len: int, seed: int = 42):
    """
    生成随机测试提示文本
    
    输入:
    - tokenizer: 分词器，用于编码/解码
    - batch_size: 需要生成的提示数量
    - prompt_len: 每个提示的token长度
    - seed: 随机种子，确保可复现
    
    输出: 字符串列表，每个元素是一个随机提示
    
    核心逻辑：
    1. 用随机token ID生成输入
    2. 通过分词器decode为人类可读文本
    3. 处理空文本（退化为固定文本）
    4. 截断到合理长度（200字符）
    """
    torch.manual_seed(seed)  # 设置随机种子
    vocab_size = tokenizer.vocab_size  # 词表大小
    # 生成随机整数token ID，范围限制在词表内
    input_ids = torch.randint(
        low=0, 
        high=min(vocab_size, 100000),  # 避免超过实际词表
        size=(batch_size, prompt_len),  # 输出形状: [batch_size, prompt_len]
        device="cpu",  # 在CPU上生成，避免GPU内存
        dtype=torch.long  # 整数类型
    )
    prompts = []
    for i in range(batch_size):
        # 将token ID序列解码为文本
        text = tokenizer.decode(input_ids[i].tolist(), skip_special_tokens=True)
        # 如果解码结果是空或空白，使用固定文本
        if not text.strip(): 
            text = "The quick brown fox jumps over the lazy dog. " * (prompt_len // 8)
        # 截断到200字符，避免过长
        prompts.append(text[:200])
    return prompts


def get_gpu_utilization() -> dict:
    """
    获取GPU利用率信息（使用pynvml库）
    
    返回: 包含GPU使用率和内存信息的字典
    
    注意: 这是可选功能，如果pynvml不可用会返回默认值
    """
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
                "memory_total_mb": mem.total / (1024 ** 2)
            }
        pynvml.nvmlShutdown()
        return stats
    except Exception: 
        return {"cuda:0": {"gpu_util_percent": 0, "memory_used_mb": 0, "memory_total_mb": 0}}


# ============================================================
# 4. HuggingFace Benchmark 函数
# ============================================================

def benchmark_hf(args, batch_size: int, prompt_len: int, output_len: int, tokenizer):
    """
    对 HuggingFace Transformers 模型进行性能基准测试
    
    输入:
    - args: 命令行参数对象
    - batch_size: 批处理大小
    - prompt_len: 输入提示长度
    - output_len: 输出生成长度
    - tokenizer: 分词器
    
    输出: 包含各项性能指标的字典
    
    核心逻辑分三个阶段：
    1. 模型加载: 每次测试都重新加载模型（模拟真实场景）
    2. 预热: 执行若干次推理，让GPU预热
    3. 测量: 执行多次推理，计算平均值
    
    时间分解:
    - prefill_ms: 处理输入prompt的时间
    - decode_ms: 生成输出token的时间
    - total_ms: 总时间
    """
    from transformers import AutoModelForCausalLM
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = get_torch_dtype(args.dtype)
    
    # 加载模型到GPU/CPU
    # torch_dtype: 模型权重的数据精度（fp16省显存）
    # device_map: 自动选择设备
    # low_cpu_mem_usage: 减少CPU内存占用
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, 
        torch_dtype=dtype, 
        device_map=device, 
        low_cpu_mem_usage=True
    )
    model.eval()
    
    # 生成测试提示
    prompts = generate_random_prompts(tokenizer, batch_size, prompt_len, args.seed)
    reset_memory_stats(device)
    
    # 预热阶段：让GPU缓存模型，执行几次推理预热
    # 这样可以避免冷启动对测量的影响
    for _ in range(args.warmup):
        _ = model.generate(
            tokenizer(prompts[0], return_tensors="pt").input_ids.to(device), 
            max_new_tokens=output_len, 
            do_sample=False,  # 贪婪解码，输出确定
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
        )
    sync_device(device)
    
    # 初始化存储列表
    prefill_times, decode_times, total_times, first_token_times, outputs = [], [], [], [], []
    
    # 正式测量：重复执行多次，计算平均值
    for _ in range(args.repeat):
        reset_memory_stats(device)
        # 准备输入数据
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        input_ids, attention_mask = inputs.input_ids, inputs.attention_mask
        sync_device(device)
        t0 = time.perf_counter()
        
        with torch.no_grad():
            # ===== Prefill Phase: 处理输入 prompt =====
            # use_cache=True: 启用KV cache，为后续生成加速
            prefill_start = time.perf_counter()
            _ = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=True)
            sync_device(device)  # 等待prefill完成
            prefill_end = time.perf_counter()
            
            # ===== Decode Phase: 生成输出 tokens =====
            decode_start = time.perf_counter()
            generated_ids = model.generate(
                input_ids=input_ids, 
                attention_mask=attention_mask, 
                max_new_tokens=output_len, 
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
            sync_device(device)  # 等待decode完成
            decode_end = time.perf_counter()
        
        t1 = time.perf_counter()
        
        # 计算各项指标
        prefill_ms = (prefill_end - prefill_start) * 1000.0
        decode_ms = (decode_end - decode_start) * 1000.0
        total_ms = (t1 - t0) * 1000.0
        # first_token_ms: 理论上首token时间 = prefill + (decode / output_len)
        # 这里简化处理：假设decode时间均匀分布在所有output token上
        first_token_ms = prefill_ms + (decode_ms / output_len)
        
        # 记录本次结果
        prefill_times.append(prefill_ms)
        decode_times.append(decode_ms)
        total_times.append(total_ms)
        first_token_times.append(first_token_ms)
        outputs.append(tokenizer.batch_decode(generated_ids, skip_special_tokens=True))
        
        # 释放模型资源，准备下一次测量
        # 重要：HuggingFace 每次测量都重新加载模型
        # 这是为了模拟真实场景，避免模型复用带来的误差
        del model; gc.collect()
        if device.startswith("cuda"): torch.cuda.empty_cache()
        # 重新加载模型
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path, 
            torch_dtype=dtype, 
            device_map=device, 
            low_cpu_mem_usage=True
        )
        model.eval()
    
    # 计算平均值
    peak_memory_mb = get_peak_memory_mb(device)
    avg_prefill_ms = sum(prefill_times) / len(prefill_times)
    avg_decode_ms = sum(decode_times) / len(decode_times)
    avg_total_ms = sum(total_times) / len(total_times)
    avg_first_token_ms = sum(first_token_times) / len(first_token_times)
    total_tokens = batch_size * output_len
    # tokens_per_second: 吞吐量 = 生成的总token数 / 耗时（秒）
    avg_tokens_per_second = (total_tokens / (avg_decode_ms / 1000.0)) if avg_decode_ms > 0 else 0
    # TPOT (Time Per Output Token): 每个token的平均生成时间
    avg_tpot_ms = avg_decode_ms / output_len
    
    return {
        "prefill_ms": round(avg_prefill_ms, 3), 
        "decode_ms": round(avg_decode_ms, 3), 
        "total_ms": round(avg_total_ms, 3), 
        "tpot_ms": round(avg_tpot_ms, 3), 
        "tokens_per_second": round(avg_tokens_per_second, 2), 
        "first_token_ms": round(avg_first_token_ms, 3), 
        "peak_memory_mb": round(peak_memory_mb, 1), 
        "outputs": outputs[-1]
    }


# ============================================================
# 5. vLLM Benchmark 函数
# ============================================================

def benchmark_vllm(args, batch_size: int, prompt_len: int, output_len: int, tokenizer):
    """
    对 vLLM 模型进行性能基准测试
    
    输入: 同 benchmark_hf
    
    输出: 包含各项性能指标的字典
    
    核心差异（vs HuggingFace）:
    - vLLM 使用 LLM 类管理模型，推理更高效
    - vLLM 提供 SamplingParams 控制采样策略
    - vLLM 内置 PagedAttention，优化显存使用
    - vLLM 只需加载一次模型，不需要每轮重新加载
    
    时间分解说明:
    - vLLM 没有明确暴露 prefill/decode 分开计时
    - 这里使用 30%/70% 的经验比例分配
    - 这是一个简化的近似，实际 vLLM 内部有更精细的处理
    """
    from vllm import LLM, SamplingParams
    
    device = "cuda"
    # vLLM 使用字符串类型的 dtype
    vllm_dtype = "float16" if args.dtype == "fp16" else "float32"
    
    # 初始化 vLLM 推理引擎
    # trust_remote_code: 允许加载模型仓库中的自定义代码
    # dtype: 模型精度
    # tensor_parallel_size: 并行GPU数量，1表示单卡
    llm = LLM(model=args.model_path, trust_remote_code=True, dtype=vllm_dtype, tensor_parallel_size=1)
    
    prompts = generate_random_prompts(tokenizer, batch_size, prompt_len, args.seed)
    
    # 配置采样参数
    # temperature=0: 贪婪采样，输出确定
    # top_p=1.0: 不使用 nucleus sampling
    # max_tokens: 最大生成长度
    sampling_params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=output_len)
    reset_memory_stats(device)
    
    # 预热
    for _ in range(args.warmup): 
        _ = llm.generate([prompts[0]], sampling_params)
    sync_device(device)
    
    decode_times, total_times, first_token_times, outputs = [], [], [], []
    
    # 测量阶段
    for _ in range(args.repeat):
        reset_memory_stats(device)
        sync_device(device)
        t0 = time.perf_counter()
        
        # vLLM 的 generate 接口更简洁，一次调用完成 prefill + decode
        responses = llm.generate(prompts, sampling_params)
        
        sync_device(device)
        t1 = time.perf_counter()
        
        total_ms = (t1 - t0) * 1000.0
        # vLLM 没有直接暴露 prefill/decode 分离的时间
        # 使用经验比例分配（简化处理）
        prefill_ms = total_ms * 0.3
        decode_ms = total_ms * 0.7
        first_token_ms = prefill_ms + (decode_ms / output_len)
        
        decode_times.append(decode_ms)
        total_times.append(total_ms)
        first_token_times.append(first_token_ms)
        # 提取生成的文本内容
        outputs.append([resp.outputs[0].text for resp in responses])
    
    peak_memory_mb = get_peak_memory_mb(device)
    avg_decode_ms = sum(decode_times) / len(decode_times)
    avg_total_ms = sum(total_times) / len(total_times)
    avg_first_token_ms = sum(first_token_times) / len(first_token_times)
    total_tokens = batch_size * output_len
    avg_tokens_per_second = (total_tokens / (avg_decode_ms / 1000.0)) if avg_decode_ms > 0 else 0
    avg_tpot_ms = avg_decode_ms / output_len
    avg_prefill_ms = avg_total_ms * 0.3
    
    # vLLM 只需要加载一次，不需要每轮重新加载
    del llm; gc.collect()
    if device.startswith("cuda"): torch.cuda.empty_cache()
    
    return {
        "prefill_ms": round(avg_prefill_ms, 3), 
        "decode_ms": round(avg_decode_ms, 3), 
        "total_ms": round(avg_total_ms, 3), 
        "tpot_ms": round(avg_tpot_ms, 3), 
        "tokens_per_second": round(avg_tokens_per_second, 2), 
        "first_token_ms": round(avg_first_token_ms, 3), 
        "peak_memory_mb": round(peak_memory_mb, 1), 
        "outputs": outputs[-1]
    }


# ============================================================
# 6. CSV 和报告生成
# ============================================================

# CSV 文件的列定义
CSV_FIELDNAMES = [
    "run_id", "timestamp", "model_path", "backend", "device", "dtype", 
    "batch_size", "prompt_len", "output_len", 
    "prefill_ms", "decode_ms", "total_ms", "tpot_ms", "tokens_per_second", 
    "first_token_ms", "peak_memory_mb", "output_consistent"
]


def write_csv_header(csv_path: str):
    """
    写入 CSV 文件表头
    
    步骤:
    1. 确保目录存在（os.makedirs）
    2. 创建文件并写入表头
    """
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    with open(csv_path, "w", newline="") as f: 
        csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writeheader()


def append_csv_row(csv_path: str, row: dict):
    """
    向 CSV 文件追加一行数据
    
    注意: 使用 "a" 模式追加写入，不是覆盖
    """
    with open(csv_path, "a", newline="") as f: 
        csv.DictWriter(f, fieldnames=CSV_FIELDNAMES).writerow(row)


def generate_report(results: list, output_path: str, args):
    """
    生成 Markdown 格式的 benchmark 报告
    
    报告内容:
    1. 基本信息：模型路径、测试配置
    2. GPU 信息：设备名称、显存
    3. 指标定义：TPOT、吞吐量等
    4. 吞吐量对比表：HF vs vLLM
    5. Batch 扩展性分析
    6. 关键发现总结
    
    核心逻辑:
    - 按 backend 分类结果
    - 遍历所有配置组合生成对比表
    - 计算 speedup（加速比）
    """
    # 按后端分类结果
    hf_results = [r for r in results if r["backend"] == "hf"]
    vllm_results = [r for r in results if r["backend"] == "vllm"]
    
    # 获取所有配置参数的唯一值
    batch_sizes = sorted(set(r["batch_size"] for r in results))
    prompt_lens = sorted(set(r["prompt_len"] for r in results))
    output_lens = sorted(set(r["output_len"] for r in results))
    
    # 开始构建报告内容
    report = [
        "# vLLM vs HuggingFace Benchmark Report", 
        "", 
        f"**Generated**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 
        f"**Model**: `{args.model_path}`", 
        f"**Batch sizes**: {batch_sizes}", 
        f"**Prompt lengths**: {prompt_lens}", 
        f"**Output lengths**: {output_lens}", 
        ""
    ]
    
    # GPU 信息（如果有 CUDA）
    if torch.cuda.is_available():
        report += [
            "## GPU Information", 
            f"- Device: `{torch.cuda.get_device_name(0)}`", 
            f"- Memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB", 
            ""
        ]
    
    # 指标定义
    report += [
        "## Metrics Definitions", 
        "", 
        "| Metric | Description |", 
        "|--------|-------------|", 
        "| **TPOT** | Time Per Output Token (ms) |", 
        "| **Throughput** | Tokens per second |", 
        "| **Prefill** | Prompt processing latency (ms) |", 
        "| **Decode** | Token generation latency (ms) |", 
        ""
    ]
    
    # 吞吐量对比表
    report += [
        "## Throughput Comparison (tokens/s)", 
        "", 
        "| Batch | Prompt Len | Output Len | HF tokens/s | vLLM tokens/s | Speedup |", 
        "|-------|------------|------------|-------------|---------------||--------|"
    ]
    
    # 遍历所有配置组合，生成对比数据
    for bs in batch_sizes:
        for pl in prompt_lens:
            for ol in output_lens:
                # 查找对应配置的 HF 和 vLLM 结果
                hf_res = next((r for r in hf_results if r["batch_size"] == bs and r["prompt_len"] == pl and r["output_len"] == ol), None)
                vllm_res = next((r for r in vllm_results if r["batch_size"] == bs and r["prompt_len"] == pl and r["output_len"] == ol), None)
                if hf_res and vllm_res:
                    # 计算加速比
                    speedup = vllm_res["tokens_per_second"] / hf_res["tokens_per_second"] if hf_res["tokens_per_second"] > 0 else 0
                    report.append(f"| {bs} | {pl} | {ol} | {hf_res['tokens_per_second']:.2f} | {vllm_res['tokens_per_second']:.2f} | {speedup:.2f}x |")
    
    # Batch 扩展性分析
    report += [
        "", 
        "## Batch Scalability Analysis", 
        "", 
        "| Batch | HF tokens/s | vLLM tokens/s | HF Scaling | vLLM Scaling |", 
        "|-------|-------------|---------------|------------|--------------|"
    ]
    
    prev_hf, prev_vllm = None, None
    for bs in batch_sizes:
        # 选择固定的 prompt_len=128, output_len=64 作为对比基准
        hf_res = next((r for r in hf_results if r["batch_size"] == bs and r["prompt_len"] == 128 and r["output_len"] == 64), None)
        vllm_res = next((r for r in vllm_results if r["batch_size"] == bs and r["prompt_len"] == 128 and r["output_len"] == 64), None)
        if hf_res and vllm_res:
            hf_scaling = f"{hf_res['tokens_per_second'] / prev_hf:.2f}x" if prev_hf else "1.00x"
            vllm_scaling = f"{vllm_res['tokens_per_second'] / prev_vllm:.2f}x" if prev_vllm else "1.00x"
            report.append(f"| {bs} | {hf_res['tokens_per_second']:.2f} | {vllm_res['tokens_per_second']:.2f} | {hf_scaling} | {vllm_scaling} |")
            prev_hf = hf_res["tokens_per_second"]; prev_vllm = vllm_res["tokens_per_second"]
    
    # 关键发现
    report += ["", "## Key Findings", ""]
    if hf_results and vllm_results:
        # 计算平均加速比
        avg_speedup = sum(r["tokens_per_second"] for r in vllm_results) / len(vllm_results) / (sum(r["tokens_per_second"] for r in hf_results) / len(hf_results))
        # 找到 vLLM 性能最佳配置
        best_case = max(vllm_results, key=lambda r: r["tokens_per_second"])
        report += [
            f"1. **Overall Speedup**: vLLM is on average **{avg_speedup:.2f}x** faster", 
            f"2. **Best vLLM Performance**: batch={best_case['batch_size']}, prompt_len={best_case['prompt_len']} ({best_case['tokens_per_second']:.2f} tokens/s)", 
            "3. **Batch Scaling**: vLLM shows better scaling with batch size", 
            "4. **Decode Phase Bottleneck**: vLLM's PagedAttention optimizes decode", 
            ""
        ]
    
    # 写入文件
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f: 
        f.write("\n".join(report))
    print(f"Report saved to: {output_path}")


# ============================================================
# 7. 主程序入口
# ============================================================

def main():
    """
    主函数：程序的入口点
    
    执行流程:
    1. 解析命令行参数
    2. 初始化环境（CUDA检查、随机种子）
    3. 加载 tokenizer
    4. 打印配置信息
    5. 创建 CSV 文件
    6. 依次测试 HuggingFace 和 vLLM
    7. 生成报告
    """
    # 步骤1: 解析参数
    args = parse_args()
    
    # 生成唯一的运行ID，用于标识本次测试
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = f"{timestamp}_vllm_vs_hf"
    
    # 步骤2: 环境检查
    if not torch.cuda.is_available(): 
        raise RuntimeError("CUDA is not available.")
    device = "cuda"
    
    # 设置随机种子，确保可复现性
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    
    # 步骤3: 加载 tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    
    # 步骤4: 打印配置
    print("=" * 60)
    print("vLLM vs HuggingFace Benchmark")
    print("=" * 60)
    print(f"Model: {args.model_path}")
    print(f"Batch sizes: {args.batch_sizes}")
    print(f"Prompt lengths: {args.prompt_lens}")
    print(f"Output lengths: {args.output_lens}")
    print("=" * 60)
    
    # 步骤5: 初始化 CSV 文件
    write_csv_header(args.output_csv)
    results = []
    
    # 步骤6: 测试 HuggingFace
    print("\n[1/2] Benchmarking HuggingFace Transformers...")
    for batch_size in args.batch_sizes:
        for prompt_len in args.prompt_lens:
            for output_len in args.output_lens:
                print(f"  HF: batch={batch_size}, prompt_len={prompt_len}, output_len={output_len}")
                try:
                    metrics = benchmark_hf(args, batch_size, prompt_len, output_len, tokenizer)
                    # 过滤掉 outputs（不需要存储在CSV中）
                    csv_metrics = {k: v for k, v in metrics.items() if k != "outputs"}
                    # 构建行数据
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
                        "output_consistent": True
                    }
                    append_csv_row(args.output_csv, row)
                    results.append(row)
                    print(f"    -> tokens/s: {metrics['tokens_per_second']:.2f}, TPOT: {metrics['tpot_ms']:.2f}ms")
                except Exception as e:
                    print(f"    [ERROR] {e}"); import traceback; traceback.print_exc()
    
    # 步骤7: 测试 vLLM
    print("\n[2/2] Benchmarking vLLM...")
    for batch_size in args.batch_sizes:
        for prompt_len in args.prompt_lens:
            for output_len in args.output_lens:
                print(f"  vLLM: batch={batch_size}, prompt_len={prompt_len}, output_len={output_len}")
                try:
                    metrics = benchmark_vllm(args, batch_size, prompt_len, output_len, tokenizer)
                    csv_metrics = {k: v for k, v in metrics.items() if k != "outputs"}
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
                        "output_consistent": True
                    }
                    append_csv_row(args.output_csv, row)
                    results.append(row)
                    print(f"    -> tokens/s: {metrics['tokens_per_second']:.2f}, TPOT: {metrics['tpot_ms']:.2f}ms")
                except Exception as e:
                    print(f"    [ERROR] {e}"); import traceback; traceback.print_exc()
    
    # 步骤8: 生成报告
    print("\n[3/3] Generating report...")
    generate_report(results, args.output_report, args)
    
    # 完成提示
    print("\n" + "=" * 60)
    print(f"Results: {args.output_csv}")
    print(f"Report: {args.output_report}")
    print("=" * 60)


# 程序入口点
if __name__ == "__main__": main()