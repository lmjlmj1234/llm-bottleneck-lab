# LLM Bottleneck Lab

LLM 推理性能基准测试工具集。

## 项目简介

本项目对比分析 HuggingFace Transformers 和 vLLM 的推理性能差异，帮助你：
- 理解 LLM 推理的性能瓶颈
- 学习 benchmark 的编写方法
- 掌握性能优化的技巧

## 主要功能

| 文件 | 说明 |
|------|------|
| `benchmarks/benchmark_vllm_vs_hf.py` | 主 benchmark 脚本，对比 HF 和 vLLM |
| `benchmarks/benchmark_practices.py` | 配套练习代码，4个实战练习 |
| `benchmarks/benchmark_bottleneck.py` | 瓶颈分析脚本 |
| `results/` | 测试结果和可视化图表（CSV） |
| `reports/` | 分析报告（vllm_vs_hf + bottleneck） |
| `utils/` | 共享工具模块 |

## 快速开始

### 1. 安装依赖

```bash
pip install torch transformers vllm
pip install matplotlib pandas
```

### 2. 运行 Benchmark

```bash
# 对比 HF 和 vLLM
python benchmarks/benchmark_vllm_vs_hf.py \
    --model_path /path/to/model \
    --batch_sizes 1 2 4 8 \
    --prompt_lens 32 128 512 \
    --output_lens 32 64
```

### 3. 学习练习

```bash
# 运行所有练习
python benchmarks/benchmark_practices.py --exercise all

# 运行单个练习
python benchmarks/benchmark_practices.py --exercise 4  # 可视化
```

## Benchmark 结果

### 性能对比

| 配置 | HuggingFace | vLLM | 加速比 |
|------|-------------|------|--------|
| batch=1 | ~50 tokens/s | ~300 tokens/s | ~6x |
| batch=8 | ~300 tokens/s | ~2400 tokens/s | ~8x |

### vLLM 优势

1. **PagedAttention**: 高效的显存管理
2. **持续批处理**: 动态调度请求
3. **CUDA Graph**: 减少内核启动开销
4. **KV Cache**: 自动管理 attention 缓存

## 学习路线

1. **核心概念**: `benchmark_vllm_vs_hf.py` 的 `benchmark_hf()` 和 `benchmark_vllm()`
2. **测量技巧**: `sync_device()`, `get_peak_memory_mb()`
3. **数据生成**: `generate_random_prompts()`
4. **报告生成**: `generate_report()`

## 目录结构

```
llm_bottleneck_lab/
├── benchmarks/           # Benchmark 脚本
│   ├── benchmark_vllm_vs_hf.py
│   ├── benchmark_practices.py
│   └── benchmark_bottleneck.py
├── utils/               # 共享工具模块
│   └── benchmark_utils.py
├── results/             # 测试结果
│   ├── vllm_vs_hf_results.csv
│   ├── bottleneck_results.csv
│   └── practice_viz_*.png
├── reports/            # 分析报告
│   ├── vllm_vs_hf_report.md
│   └── bottleneck_report.md
└── README.md
```

## 许可证

MIT License