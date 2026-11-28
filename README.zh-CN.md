# 消费级统一内存核显 MoE 大模型投机解码加速研究与工具集

[English](README.md) | **简体中文**

本项目针对无独立显卡的消费级统一内存平台（实测环境：**Intel Core Ultra 5 225H · Intel Arc 130T 核显 · 32 GB LPDDR5X-8400 · Vulkan**）运行 26B–35B 级稀疏混合专家（MoE）大语言模型的内存带宽瓶颈，开展从 Roofline 理论建模到 `llama.cpp` 源码级改良的全链路实证研究，并提供跨平台可复用的补丁与自动化测速脚本。

---

## 核心成果

1. **方案 B：熵自适应软接受投机校验（`patches/patch_soft_accept.py`，已投产）**
   - 仅改动 `common/sampling.cpp` 约 35 行代码，零额外 GPU 算子开销，未设环境变量时 100% 退回原版无损逻辑。
   - **低熵区严格无损**（$p_{\max} > 0.75$，保护代码语法与逻辑）；**高熵文学区按相对概率比放行**（$p_{\text{main}}(x_i) \ge \max(\gamma \cdot p_{\max}, p_{\text{floor}})$），打破中文自然语言的草稿链式截断。
   - 实测使 `G4-MeroMero-26B` 文学故事从 `15.10` 升至 **`18.39 tok/s`（+21.8%）**、代码突破 **`20.12 tok/s`**；使 `Qwen3.6-35B-A3B` 文学故事升至 **`16.71 tok/s`（+5.2%）**、`MTP=2` 同档位代码提速 **+22.6%**（`14.71 -> 18.04 tok/s`）。
2. **上游 Intel Arc Vulkan 64B 对齐缺陷修复与 DSpark 适配（`patches/patch_dspark_vk_fix.py`，已投产）**
   - 定位 `Inkling-2-Mini`（$n_{\text{vocab}} = 200058$ 非 16 倍数，导致草稿 `logits` 偏移 $800232 \equiv 40 \pmod{64}$）撞断 `ggml-vulkan.cpp:6464` 断言的根因。
   - 将 `common/speculative.cpp` 中 3 处草稿 `top_k(10)` 采样回退 CPU（`< 0.2 ms`），完整保留 504 MB DSpark 网络运行在核显（`-ngld 99`），代码/工作场景净提速 **+7.5%**（`9.22 -> 9.91 tok/s`）。
3. **方案 A：MoE 专家亲和合并（`patches/experimental/`，已证伪止损）**
   - 经双模型 A/B 实测证实：每层新增 ~6 个 Vulkan 小算子在主力档位 `MTP=2` 上反亏 `-6.1% ~ -17.8%`，遂果断回退以保证生产内核零额外调度开销。

---

## 主力模型实测汇总（Intel Arc 130T，384 tokens）

| 模型 | 基准任务 | 优化前基线 | 优化后实测 | 净提升 | 接受率 | 推荐配置 |
|---|---|---:|---:|---:|---:|---|
| **G4-MeroMero-26B-A4B** | 文学故事 | 15.10 tok/s | **18.39 tok/s** | **+21.8%** | 79.8% | `MTP=1, gamma=0.35` |
| **G4-MeroMero-26B-A4B** | 代码题 | 19.92 tok/s | **20.12 tok/s** | +1.0% | 79.7% | `MTP=2, gamma=0.35` |
| **Qwen3.6-35B-A3B** | 文学故事 | 15.89 tok/s | **16.71 tok/s** | **+5.2%** | 58.4% | `MTP=2, gamma=0.35` |
| **Qwen3.6-35B-A3B** | 代码题（同档 `MTP=2`） | 14.71 tok/s | **18.04 tok/s** | **+22.6%** | 68.6% | `MTP=2, gamma=0.35` |
| **Inkling-2-Mini (Looped×3)** | 代码/工作 | 9.22 tok/s | **9.91 tok/s** | **+7.5%** | 46.9% | `DSpark n=3, -ngld 99, gamma=0.35` |

![三主力模型实测提速与方案 A 证伪对照](assets/fig1_production_and_scheme_a.png)
![G4 方案 B 扫参与 Inkling DSpark 盈亏平衡](assets/fig2_scheme_b_and_dspark.png)

---

## 快速上手

### 1. 给 `llama.cpp` 应用补丁并编译
```bash
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
python patches/patch_soft_accept.py ./llama.cpp
python patches/patch_dspark_vk_fix.py ./llama.cpp   # 可选：Intel Arc Vulkan 跑 Inkling-2-Mini DSpark 必打

cmake -B llama.cpp/build -S llama.cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON
cmake --build llama.cpp/build --target llama-server -j 8
```

### 2. 通过环境变量开启方案 B（跨 CUDA / Metal / Vulkan / CPU 通用）
```powershell
$env:LLAMA_SPEC_SOFT_GAMMA = "0.35"
$env:LLAMA_SPEC_SOFT_PMAX  = "0.75"
$env:LLAMA_SPEC_SOFT_MINP  = "0.02"
```

### 3. 运行自动化评测脚本
```bash
node bench/bench-mtp-speed.cjs \
  --llama-bin ./llama.cpp/build/bin/llama-server \
  --model ./models/your-model.gguf \
  --mtp off,1,2,4 \
  --prompts-file ./bench/sample_prompts.json
```

---

## 目录结构
- `patches/`：生产补丁（`patch_soft_accept.py`、`patch_dspark_vk_fix.py`）与实验性负结果归档（`experimental/patch_moe_coalesce_v1.py`）。
- `bench/`：独立 Node.js 多任务 MTP 测速脚本（`bench-mtp-speed.cjs`）及标准任务模板（`sample_prompts.json`）。
- `assets/`：高清实测对比图表。
- `report/`：完整学术与工程归档报告（[PDF](report/local_llm_inference_optimization_report.pdf)）。
