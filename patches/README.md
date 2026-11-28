# Patches for `llama.cpp`

## Production Patches
1. **`patch_soft_accept.py` (Scheme B — Entropy-Adaptive Soft-Accept)**
   - Modifies `common/sampling.cpp` (~35 lines, zero extra GPU ops).
   - Controlled via environment variables: `LLAMA_SPEC_SOFT_GAMMA` (recommended `0.35`, default `0` = disabled), `LLAMA_SPEC_SOFT_PMAX` (`0.75`), `LLAMA_SPEC_SOFT_MINP` (`0.02`).
   - Compatible with all backends (Vulkan, CUDA, Metal, ROCm, CPU).
2. **`patch_dspark_vk_fix.py` (Intel Arc Vulkan 64B Alignment Fix for DSpark)**
   - Modifies 3 `llama_set_sampler(ctx_dft, ...)` call sites in `common/speculative.cpp` so draft `top_k(10)` falls back to CPU (`< 0.2 ms`) while keeping 100% of the 504 MB DSpark network on Vulkan (`-ngld 99`).

## Experimental / Negative-Result Archive
- **`experimental/patch_moe_coalesce_v1.py` (Scheme A — Falsified)**: Retained strictly for negative-result reproducibility. Do not apply to production builds on Vulkan iGPUs.
