# 消费级统一内存核显 MoE 大模型投机解码加速研究与工具集

[English](README.md) | **简体中文**

本项目针对无独立显卡的消费级统一内存平台（实测环境：**Intel Core Ultra 5 225H · Intel Arc 130T 核显 · 32 GB LPDDR5X-8400 · Vulkan**）运行 26B–35B 级稀疏混合专家（MoE）大语言模型的内存带宽瓶颈，开展从 Roofline 理论建模到 `llama.cpp` 源码级改良的全链路实证研究，并提供跨平台可复用的补丁与自动化测速脚本。

[熟练度系统](https://github.com/jinanzhi/proficiency-studio) 在 Arc 和其他显卡上共用一套 Vulkan 引擎。用 [ca717f3](https://github.com/ggml-org/llama.cpp/commit/ca717f3052fc52acb9c0849df901ced6dab34150) 编译[工作台补丁](patches/STUDIO.md)。复现早期投机解码实验请另用 [56354d9](https://github.com/ggml-org/llama.cpp/commit/56354d960f6da37d0de1d52f3cc5254b24298423)，见[版本说明](docs/v0.1.0.md)。


## Vulkan 正交投影

新增 `--cvec-mode project`。每层方向单独归一化，按 token 与残差通道独立计算。强度 0 保持输入，1 移除该方向。默认加法行为不变。

Intel Arc 130T 实测 2048 维、4 通道、7 token 的最大绝对误差低于 9e-8。Windows 用户可在 x64 开发者 PowerShell 中用 `.\rebuild.ps1` 编译。更换上游版本后必须核对补丁并重新编译整套程序与动态库。DSpark 对齐问题优先试 `--no-spec-draft-backend-sampling`。[用法与验证](patches/README.md)

---

## 核心成果

1. **基于候选概率的软接受** ([soft-accept.patch](patches/soft-accept.patch))
   - 仅改动 `common/sampling.cpp` 约 35 行代码，零额外 GPU 算子开销，未设环境变量时 100% 退回原版无损逻辑。
   - 开启后，校验器根据候选词与最高概率词的概率比决定是否放行，输出可能改变。
   - 实测使 `G4-MeroMero-26B` 文学故事从 `15.10` 升至 **`18.39 tok/s`（+21.8%）**、代码突破 **`20.12 tok/s`**；使 `Qwen3.6-35B-A3B` 文学故事升至 **`16.71 tok/s`（+5.2%）**、`MTP=2` 同档位代码提速 **+22.6%**（`14.71 -> 18.04 tok/s`）。
2. **Intel Arc Vulkan 与 DSpark 的 64 字节对齐处理**
   - 定位 `Inkling-2-Mini`（$n_{\text{vocab}} = 200058$ 非 16 倍数，导致草稿 `logits` 偏移 $800232 \equiv 40 \pmod{64}$）撞断 `ggml-vulkan.cpp:6464` 断言的根因。
   - 将 `common/speculative.cpp` 中 3 处草稿 `top_k(10)` 采样回退 CPU（`< 0.2 ms`），完整保留 504 MB DSpark 网络运行在核显（`-ngld 99`），代码/工作场景净提速 **+7.5%**（`9.22 -> 9.91 tok/s`）。
3. **方案 A：MoE 专家亲和合并（历史实验，已证伪止损）**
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
git init llama.cpp
git -C llama.cpp remote add origin https://github.com/ggml-org/llama.cpp.git
git -C llama.cpp fetch --depth 1 origin 56354d960f6da37d0de1d52f3cc5254b24298423
git -C llama.cpp checkout --detach FETCH_HEAD
git -C llama.cpp apply --check ../patches/soft-accept.patch ../patches/cvec-project.patch
git -C llama.cpp apply ../patches/soft-accept.patch ../patches/cvec-project.patch
cmake -B llama.cpp/build -S llama.cpp -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DLLAMA_BUILD_SERVER=ON -DLLAMA_OPENSSL=OFF
cmake --build llama.cpp/build --target llama-server -j 7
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
- [补丁、验证方法与升级说明](patches/README.md)
- `bench/`：独立 Node.js 多任务 MTP 测速脚本（`bench-mtp-speed.cjs`）及标准任务模板（`sample_prompts.json`）。
- `assets/`：高清实测对比图表。
- `report/`：完整学术与工程归档报告（[PDF](report/local_llm_inference_optimization_report.pdf)）。
