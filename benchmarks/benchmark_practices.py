"""
benchmark_practices.py

这是 benchmark_vllm_vs_hf.py 的配套练习文件。
包含4个练习，帮助你深入理解性能测试的核心逻辑。

使用方法：
    # 练习1: 修改配置测试
    python benchmarks/benchmark_practices.py --exercise 1
    
    # 练习2: 添加新指标
    python benchmarks/benchmark_practices.py --exercise 2
    
    # 练习3: 简化测量
    python benchmarks/benchmark_practices.py --exercise 3
    
    # 练习4: 生成可视化
    python benchmarks/benchmark_practices.py --exercise 4
    
    # 运行所有练习
    python benchmarks/benchmark_practices.py --exercise all
"""

import argparse
import csv
import os
import sys
import time
import gc
from datetime import datetime
from pathlib import Path

import torch
import matplotlib
matplotlib.use('Agg')  # 无头模式，不显示图形窗口
import matplotlib.pyplot as plt

# ============================================================
# 配置和工具函数
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

MODEL_PATH = "/mnt/e/vllm_awq_qwen_exp/models/Qwen2.5-0.5B-Instruct"
DEFAULT_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ----------------------------------------------------------
# 工具函数 1: sync_device() - GPU同步
# ----------------------------------------------------------
def sync_device(device: str):
    """
    同步 GPU 操作
    
    为什么需要同步？
    - GPU 计算是异步的：代码执行后，GPU可能还在计算
    - 如果不等待，计算时间就测不准
    - 调用 synchronize() 会阻塞，直到GPU完成所有任务
    
    场景示例：
        t0 = time.perf_counter()
        model(input_ids)  # GPU开始计算
        # 此时 t0 的测量还没完成，因为GPU在异步执行
        sync_device("cuda")  # 等待GPU完成
        t1 = time.perf_counter()
        # 现在 t1-t0 才是真正的计算时间
    """
    if device.startswith("cuda"): 
        torch.cuda.synchronize()


def reset_memory_stats(device: str):
    """重置GPU内存统计"""
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.empty_cache()


# ----------------------------------------------------------
# 工具函数 2: get_peak_memory_mb() - 显存测量
# ----------------------------------------------------------
def get_peak_memory_mb(device: str) -> float:
    """
    获取峰值显存使用量（MB）
    
    原理：
    - torch.cuda.max_memory_allocated() 返回以来最大显存分配
    - 单位是字节，需要除以 (1024^2) 转成 MB
    
    注意：
    - 需要在测试前调用 reset_memory_stats()
    - 否则会累计之前测量的峰值
    """
    if device.startswith("cuda"): 
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


# ----------------------------------------------------------
# 工具函数 3: generate_random_prompts() - 生成测试数据
# ----------------------------------------------------------
def generate_random_prompts(tokenizer, batch_size: int, prompt_len: int, seed: int = 42):
    """
    生成随机测试提示
    
    核心逻辑分4步：
    1. 设置随机种子（确保可复现）
    2. 生成随机token ID序列
    3. 解码为人类可读文本
    4. 处理空文本和长度截断
    
    为什么用随机token？
    - 测试不同长度输入的影响
    - 真实数据可能长短不一
    """
    torch.manual_seed(seed)
    vocab_size = tokenizer.vocab_size
    
    # 生成随机整数 [0, min(vocab_size, 100000))
    # size=(batch_size, prompt_len) 生成二维张量
    input_ids = torch.randint(
        low=0, 
        high=min(vocab_size, 100000),
        size=(batch_size, prompt_len),
        device="cpu",  # CPU上生成，节省GPU显存
        dtype=torch.long
    )
    
    prompts = []
    for i in range(batch_size):
        # tokenizer.decode: 将token ID转回文本
        text = tokenizer.decode(input_ids[i].tolist(), skip_special_tokens=True)
        
        # 如果解码结果是空（全是特殊token），用固定文本替代
        if not text.strip():
            text = "The quick brown fox jumps over the lazy dog. " * (prompt_len // 8)
        
        # 截断到200字符，避免过长
        prompts.append(text[:200])
    
    return prompts


# ============================================================
# 练习 1: 修改测试配置
# ============================================================

def exercise_1_custom_config():
    """
    练习1: 修改测试配置
    
    学习目标：
    - 理解 argparse 如何接收命令行参数
    - 如何自定义测试配置
    - 如何运行 benchmark
    
    任务：
    - 测试更大的 batch_size: 16, 32, 64
    - 测试更长的 prompt_len: 1024, 2048
    - 观察性能变化趋势
    """
    print("\n" + "=" * 60)
    print("练习 1: 自定义配置测试")
    print("=" * 60)
    print("\n学习重点：")
    print("1. argparse 的 nargs='+' 表示接收多个值")
    print("2. 如何通过命令行覆盖默认值")
    print("3. 不同配置对性能的影响")
    print()
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # 练习：尝试不同的配置
    configs = [
        {"name": "batch=16, prompt=32", "batch_size": 16, "prompt_len": 32, "output_len": 32},
        {"name": "batch=16, prompt=128", "batch_size": 16, "prompt_len": 128, "output_len": 32},
        {"name": "batch=32, prompt=32", "batch_size": 32, "prompt_len": 32, "output_len": 32},
        {"name": "batch=32, prompt=128", "batch_size": 32, "prompt_len": 128, "output_len": 32},
    ]
    
    print("开始测试自定义配置...\n")
    
    results = []
    for config in configs:
        print(f"配置: {config['name']}")
        
        # 加载模型
        model = AutoModelForCausalLM.from_pretrained(
            MODEL_PATH,
            torch_dtype=torch.float16,
            device_map=device,
            low_cpu_mem_usage=True
        )
        model.eval()
        
        # 生成测试数据
        prompts = generate_random_prompts(tokenizer, config["batch_size"], config["prompt_len"])
        
        # 预热
        for _ in range(2):
            _ = model.generate(
                tokenizer(prompts[0], return_tensors="pt").input_ids.to(device),
                max_new_tokens=config["output_len"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
        sync_device(device)
        
        # 测量
        reset_memory_stats(device)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        
        t0 = time.perf_counter()
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=config["output_len"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
        sync_device(device)
        t1 = time.perf_counter()
        
        total_ms = (t1 - t0) * 1000
        total_tokens = config["batch_size"] * config["output_len"]
        tokens_per_second = total_tokens / (total_ms / 1000)
        
        print(f"  -> 总耗时: {total_ms:.2f} ms")
        print(f"  -> 吞吐量: {tokens_per_second:.2f} tokens/s")
        
        results.append({
            "config": config["name"],
            "total_ms": total_ms,
            "tokens_per_second": tokens_per_second
        })
        
        del model
        gc.collect()
        torch.cuda.empty_cache()
    
    print("\n练习1完成！")
    print("思考：你发现了什么趋势？")
    print("- batch 增加时，吞吐量如何变化？")
    print("- prompt_len 增加时，性能如何变化？")
    
    return results


# ============================================================
# 练习 2: 添加新指标
# ============================================================

def exercise_2_new_metrics():
    """
    练习2: 添加新指标 - 每秒请求数
    
    学习目标：
    - 理解如何计算衍生指标
    - 理解不同指标的含义和用途
    
    新增指标：
    - requests_per_second: 每秒处理的请求数
    - requests_per_second = batch_size / (total_time_in_seconds)
    """
    print("\n" + "=" * 60)
    print("练习 2: 添加新指标")
    print("=" * 60)
    print("\n学习重点：")
    print("1. 如何从基本测量结果计算衍生指标")
    print("2. 各种性能指标的含义：")
    print("   - tokens/s: 吞吐量，表示处理速度")
    print("   - requests/s: 每秒请求数，表示并发能力")
    print("   - latency: 延迟，表示响应时间")
    print()
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    # 测试配置
    batch_size = 4
    prompt_len = 128
    output_len = 64
    
    print(f"配置: batch={batch_size}, prompt_len={prompt_len}, output_len={output_len}\n")
    
    # 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=device,
        low_cpu_mem_usage=True
    )
    model.eval()
    
    # 生成测试数据
    prompts = generate_random_prompts(tokenizer, batch_size, prompt_len)
    
    # 预热
    for _ in range(2):
        _ = model.generate(
            tokenizer(prompts[0], return_tensors="pt").input_ids.to(device),
            max_new_tokens=output_len,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
        )
    sync_device(device)
    
    # 测量（多次取平均）
    num_runs = 5
    total_times = []
    
    for run in range(num_runs):
        reset_memory_stats(device)
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        
        t0 = time.perf_counter()
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=output_len,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
        sync_device(device)
        t1 = time.perf_counter()
        
        total_times.append((t1 - t0) * 1000)  # 毫秒
        print(f"  运行 {run+1}: {(t1-t0)*1000:.2f} ms")
    
    # 计算统计量
    avg_total_ms = sum(total_times) / len(total_times)
    total_tokens = batch_size * output_len
    
    # ===== 关键计算公式 =====
    tokens_per_second = total_tokens / (avg_total_ms / 1000)  # 吞吐量
    requests_per_second = batch_size / (avg_total_ms / 1000)   # 每秒请求数
    avg_latency_ms = avg_total_ms / batch_size                 # 平均请求延迟
    tpot_ms = avg_total_ms / output_len                        # 每token时间
    
    print(f"\n--- 计算结果 ---")
    print(f"总耗时: {avg_total_ms:.2f} ms")
    print(f"总Token数: {total_tokens}")
    print()
    print(f"【新增指标】")
    print(f"  - tokens/s (吞吐量): {tokens_per_second:.2f}")
    print(f"  - requests/s (每秒请求数): {requests_per_second:.2f}")
    print()
    print(f"【常规指标】")
    print(f"  - avg_latency_ms (平均延迟): {avg_latency_ms:.2f} ms/请求")
    print(f"  - tpot_ms (每token时间): {tpot_ms:.2f} ms/token")
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    print("\n练习2完成！")
    print("思考：你觉得哪个指标最重要？为什么？")
    
    return {
        "tokens_per_second": tokens_per_second,
        "requests_per_second": requests_per_second,
        "avg_latency_ms": avg_latency_ms,
        "tpot_ms": tpot_ms
    }


# ============================================================
# 练习 3: 简化测量（不重新加载模型）
# ============================================================

def exercise_3_single_load():
    """
    练习3: 简化测量流程
    
    学习目标：
    - 理解模型加载对测量的影响
    - 学会优化测量流程
    - 比较"每次加载"和"一次加载"的差异
    
    问题：
    benchmark_hf() 每次测试都重新加载模型，这会：
    1. 浪费时间（加载模型很慢）
    2. 更接近真实场景（每次请求都是新模型）
    
    但有时候我们只想快速测试性能，应该怎么做？
    """
    print("\n" + "=" * 60)
    print("练习 3: 简化测量（一次加载，多次测试）")
    print("=" * 60)
    print("\n学习重点：")
    print("1. 理解为什么 benchmark_hf 每次都重新加载模型")
    print("2. 学会编写更快速的测量代码")
    print("3. 理解两种方法的权衡")
    print()
    
    from transformers import AutoTokenizer, AutoModelForCausalLM
    
    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    
    print("Step 1: 加载模型（只加载一次）...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.float16,
        device_map=device,
        low_cpu_mem_usage=True
    )
    model.eval()
    print("模型加载完成！\n")
    
    # 测试不同配置（共用同一个模型）
    configs = [
        {"batch": 1, "prompt": 32, "output": 32},
        {"batch": 2, "prompt": 64, "output": 32},
        {"batch": 4, "prompt": 128, "output": 64},
        {"batch": 8, "prompt": 256, "output": 64},
    ]
    
    print("Step 2: 使用同一个模型测试不同配置...")
    print("-" * 50)
    
    results = []
    for i, config in enumerate(configs):
        prompts = generate_random_prompts(tokenizer, config["batch"], config["prompt"])
        
        # 预热（第一次需要）
        if i == 0:
            for _ in range(2):
                _ = model.generate(
                    tokenizer(prompts[0], return_tensors="pt").input_ids.to(device),
                    max_new_tokens=config["output"],
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
                )
            sync_device(device)
        
        # 测量
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        
        t0 = time.perf_counter()
        with torch.no_grad():
            generated_ids = model.generate(
                input_ids=inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=config["output"],
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
            )
        sync_device(device)
        t1 = time.perf_counter()
        
        total_ms = (t1 - t0) * 1000
        tokens_per_second = (config["batch"] * config["output"]) / (total_ms / 1000)
        
        print(f"配置 {config}: {total_ms:.2f} ms, {tokens_per_second:.2f} tokens/s")
        
        results.append({
            "batch": config["batch"],
            "prompt": config["prompt"],
            "output": config["output"],
            "total_ms": total_ms,
            "tokens_per_second": tokens_per_second
        })
    
    print("-" * 50)
    print("\n练习3完成！")
    print("\n对比思考：")
    print("- 这种方法和 benchmark_hf 有什么区别？")
    print("- 什么时候应该用哪种方法？")
    print("  - 快速探索：一次加载，多次测试")
    print("  - 真实场景模拟：每次加载，模拟冷启动")
    
    del model
    gc.collect()
    torch.cuda.empty_cache()
    
    return results


# ============================================================
# 练习 4: 生成可视化图表
# ============================================================

def exercise_4_visualization():
    """
    练习4: 从CSV读取数据并生成可视化图表
    
    学习目标：
    - 学会读取CSV文件
    - 使用matplotlib绘制对比图
    - 理解数据可视化的重要性
    
    输出：
    - results/practice_viz_throughput.png: 吞吐量对比图
    - results/practice_viz_scaling.png: 扩展性分析图
    """
    print("\n" + "=" * 60)
    print("练习 4: 生成可视化图表")
    print("=" * 60)
    print("\n学习重点：")
    print("1. 如何读取CSV文件")
    print("2. 如何使用matplotlib创建图表")
    print("3. 如何解读可视化结果")
    print()
    
    # 读取CSV数据
    csv_path = PROJECT_ROOT / "results" / "vllm_vs_hf_results.csv"
    
    if not csv_path.exists():
        print(f"错误：找不到CSV文件 {csv_path}")
        print("请先运行 benchmark_vllm_vs_hf.py 生成数据")
        return None
    
    print(f"读取数据: {csv_path}")
    
    # 解析CSV
    results = []
    with open(csv_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append(row)
    
    print(f"读取到 {len(results)} 条记录\n")
    
    # 转换数据类型
    for r in results:
        r['batch_size'] = int(r['batch_size'])
        r['prompt_len'] = int(r['prompt_len'])
        r['output_len'] = int(r['output_len'])
        r['tokens_per_second'] = float(r['tokens_per_second'])
    
    # 分离 HF 和 vLLM 数据
    hf_data = [r for r in results if r['backend'] == 'hf']
    vllm_data = [r for r in results if r['backend'] == 'vllm']
    
    # ===== 图1: 吞吐量对比 =====
    plt.figure(figsize=(12, 6))
    
    # 选择固定的 prompt_len 和 output_len 进行对比
    prompt_len = 128
    output_len = 64
    
    hf_filtered = [r for r in hf_data if r['prompt_len'] == prompt_len and r['output_len'] == output_len]
    vllm_filtered = [r for r in vllm_data if r['prompt_len'] == prompt_len and r['output_len'] == output_len]
    
    batch_sizes = sorted(set(r['batch_size'] for r in hf_filtered))
    hf_tokens = [r['tokens_per_second'] for r in hf_filtered]
    vllm_tokens = [r['tokens_per_second'] for r in vllm_filtered]
    
    x = range(len(batch_sizes))
    width = 0.35
    
    plt.bar([i - width/2 for i in x], hf_tokens, width, label='HuggingFace', color='steelblue')
    plt.bar([i + width/2 for i in x], vllm_tokens, width, label='vLLM', color='darkorange')
    
    plt.xlabel('Batch Size')
    plt.ylabel('Tokens per Second')
    plt.title(f'Throughput Comparison (prompt_len={prompt_len}, output_len={output_len})')
    plt.xticks(x, batch_sizes)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, (hf_val, vllm_val) in enumerate(zip(hf_tokens, vllm_tokens)):
        plt.text(i - width/2, hf_val + 20, f'{hf_val:.0f}', ha='center', fontsize=8)
        plt.text(i + width/2, vllm_val + 20, f'{vllm_val:.0f}', ha='center', fontsize=8)
    
    output_dir = PROJECT_ROOT / "results"
    os.makedirs(output_dir, exist_ok=True)
    
    plt.tight_layout()
    plt.savefig(output_dir / "practice_viz_throughput.png", dpi=150)
    print(f"图1已保存: {output_dir / 'practice_viz_throughput.png'}")
    
    # ===== 图2: 加速比分析 =====
    plt.figure(figsize=(10, 6))
    
    speedups = [vllm_tokens[i] / hf_tokens[i] for i in range(len(hf_tokens))]
    
    plt.bar(batch_sizes, speedups, color='seagreen', width=0.6)
    plt.xlabel('Batch Size')
    plt.ylabel('Speedup (vLLM / HuggingFace)')
    plt.title(f'vLLM Speedup vs HuggingFace (prompt_len={prompt_len}, output_len={output_len})')
    plt.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='No speedup')
    plt.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, speedup in enumerate(speedups):
        plt.text(batch_sizes[i], speedup + 0.1, f'{speedup:.2f}x', ha='center', fontsize=10)
    
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "practice_viz_scaling.png", dpi=150)
    print(f"图2已保存: {output_dir / 'practice_viz_scaling.png'}")
    
    # ===== 图3: 显存使用对比 =====
    plt.figure(figsize=(10, 6))
    
    hf_mem = [float(r['peak_memory_mb']) for r in hf_filtered]
    vllm_mem = [float(r['peak_memory_mb']) for r in vllm_filtered]
    
    plt.bar([i - width/2 for i in x], hf_mem, width, label='HuggingFace', color='steelblue')
    plt.bar([i + width/2 for i in x], vllm_mem, width, label='vLLM', color='darkorange')
    
    plt.xlabel('Batch Size')
    plt.ylabel('Peak Memory (MB)')
    plt.title(f'Peak Memory Usage (prompt_len={prompt_len}, output_len={output_len})')
    plt.xticks(x, batch_sizes)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(output_dir / "practice_viz_memory.png", dpi=150)
    print(f"图3已保存: {output_dir / 'practice_viz_memory.png'}")
    
    print("\n练习4完成！")
    print(f"\n图表文件位置: {output_dir}")
    print("- practice_viz_throughput.png: 吞吐量对比")
    print("- practice_viz_scaling.png: 加速比分析")
    print("- practice_viz_memory.png: 显存使用对比")
    print("\n思考：")
    print("- vLLM 在所有 batch size 下都更快吗？")
    print("- 显存使用差异说明了什么？")
    
    return results


# ============================================================
# 主程序入口
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Benchmark 练习文件")
    parser.add_argument("--exercise", type=str, default="all", 
                        choices=["1", "2", "3", "4", "all"],
                        help="选择要运行的练习: 1, 2, 3, 4, 或 all")
    args = parser.parse_args()
    
    print("\n" + "=" * 70)
    print(" " * 20 + "Benchmark 练习项目")
    print("=" * 70)
    
    if args.exercise == "1" or args.exercise == "all":
        exercise_1_custom_config()
    
    if args.exercise == "2" or args.exercise == "all":
        exercise_2_new_metrics()
    
    if args.exercise == "3" or args.exercise == "all":
        exercise_3_single_load()
    
    if args.exercise == "4" or args.exercise == "all":
        exercise_4_visualization()
    
    print("\n" + "=" * 70)
    print(" " * 20 + "所有练习完成！")
    print("=" * 70)
    print("\n下一步：")
    print("1. 查看生成的图表文件")
    print("2. 修改代码中的参数，尝试不同配置")
    print("3. 挑战：写一个你自己的 benchmark！")
    print()


if __name__ == "__main__":
    import sys
    main()