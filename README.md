# Unified-Memory iGPU MoE Speculative Decoding Optimization

**English** | [简体中文](README.zh-CN.md)

An empirical systems study and practical `llama.cpp` optimization toolkit for accelerating 26B–35B sparse Mixture-of-Experts (MoE) LLMs on bandwidth-constrained unified-memory integrated GPUs (evaluated on **Intel Core Ultra 5 225H · Intel Arc 130T iGPU · 32 GB LPDDR5X-8400 · Vulkan**).

[Proficiency Studio](https://github.com/jinanzhi/proficiency-studio) uses one Vulkan build for Arc and other GPUs. Apply [studio.patch](patches/STUDIO.md) to [ca717f3](https://github.com/ggml-org/llama.cpp/commit/ca717f3052fc52acb9c0849df901ced6dab34150). For the older speculative decoding experiments, start separately from [56354d9](https://github.com/ggml-org/llama.cpp/commit/56354d960f6da37d0de1d52f3cc5254b24298423). [Reproduction notes](docs/v0.1.0.md)


## Vulkan orthogonal projection

The new `--cvec-mode project` option normalizes each layer direction and projects each token and residual channel independently. Zero preserves the input and one removes that direction. Additive mode remains the default.

Maximum absolute error was below 9e-8 on Intel Arc 130T for a 2048-wide tensor with four channels and seven tokens. Windows users can run `.\rebuild.ps1` in x64 Developer PowerShell. Recheck patches and rebuild the executable and libraries together after each upstream update. For DSpark alignment issues try `--no-spec-draft-backend-sampling` first. [Usage and verification](patches/README.md)

---

## Key Contributions

1. **Probability-based soft acceptance** ([soft-accept.patch](patches/soft-accept.patch))
   - Zero extra GPU operator overhead (~35 lines in `common/sampling.cpp`, disabled by default unless env vars are set).
   - When enabled, the verifier can accept a different token based on its probability relative to the most likely token. This can change the output.
   - Achieves **+21.8%** speedup on `G4-MeroMero-26B-A4B` literary writing (`15.10 -> 18.39 tok/s`, coding `20.12 tok/s`) and **+22.6%** on `Qwen3.6-35B-A3B` (`MTP=2` coding `14.71 -> 18.04 tok/s`, literary `+5.2%`).
2. **DSpark and Intel Arc Vulkan alignment**
   - Diagnosed a `ggml-vulkan.cpp:6464` crash on `Inkling-2-Mini` (`n_vocab = 200058 -> 200058 * 4 = 800232 ≡ 40 mod 64`) under `-ngld 99`.
   - CPU fallback of the 3 draft `top_k(10)` samplers (`<0.2 ms`) keeps the full 504 MB DSpark network on Vulkan and achieves **+7.5%** net speedup on coding tasks (`9.22 -> 9.91 tok/s`).
3. **Controlled A/B Falsification of Per-Layer MoE Routing Coalescing (historical experiment — Reverted)**:
   - Proved that adding ~6 small Vulkan ops per layer (~240 extra dispatches/step) yields `+12%–13.7%` at `MTP=4` but causes **-6.1% to -17.8% regression** at the primary `MTP=2` operating point. Reverted cleanly to preserve zero-overhead production inference.

---

## Benchmark Summary (Intel Arc 130T, 384 tokens)

| Model | Benchmark Task | Baseline | Optimized | Net Gain | Accept Rate | Config |
|---|---|---:|---:|---:|---:|---|
| **G4-MeroMero-26B-A4B** | Literary Story | 15.10 tok/s | **18.39 tok/s** | **+21.8%** | 79.8% | `MTP=1, gamma=0.35` |
| **G4-MeroMero-26B-A4B** | Coding | 19.92 tok/s | **20.12 tok/s** | +1.0% | 79.7% | `MTP=2, gamma=0.35` |
| **Qwen3.6-35B-A3B** | Literary Story | 15.89 tok/s | **16.71 tok/s** | **+5.2%** | 58.4% | `MTP=2, gamma=0.35` |
| **Qwen3.6-35B-A3B** | Coding (`MTP=2` iso-depth) | 14.71 tok/s | **18.04 tok/s** | **+22.6%** | 68.6% | `MTP=2, gamma=0.35` |
| **Inkling-2-Mini (Looped×3)** | Coding / Work | 9.22 tok/s | **9.91 tok/s** | **+7.5%** | 46.9% | `DSpark n=3, -ngld 99, gamma=0.35` |

![Production Gains and Scheme A Falsification](assets/fig1_production_and_scheme_a.png)
![Scheme B Sweep and DSpark Break-Even](assets/fig2_scheme_b_and_dspark.png)

---

## Quick Start

### 1. Apply Production Patches & Build `llama.cpp`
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

### 2. Enable Scheme B via Environment Variables
```bash
export LLAMA_SPEC_SOFT_GAMMA=0.35
export LLAMA_SPEC_SOFT_PMAX=0.75
export LLAMA_SPEC_SOFT_MINP=0.02
```

### 3. Run the Benchmark Suite
```bash
node bench/bench-mtp-speed.cjs \
  --llama-bin ./llama.cpp/build/bin/llama-server \
  --model ./models/your-model.gguf \
  --mtp off,1,2,4 \
  --prompts-file ./bench/sample_prompts.json
```

---

## Repository Structure
- [Patches, validation and upgrades](patches/README.md)
- `bench/` — Standalone Node.js MTP benchmark script (`bench-mtp-speed.cjs`) & clean prompt template (`sample_prompts.json`).
- `assets/` — Measured benchmark plots.
- `report/` — Full archived technical report ([PDF](report/local_llm_inference_optimization_report.pdf)).
