I tested speculative decoding on an Intel Arc 130T sharing 32 GB of LPDDR5X-8400 with a Core Ultra 5 225H. The most useful negative result came from merging MoE routing operations. Adding roughly six small Vulkan operations per layer slowed MTP=2 by 6.1–17.8%, even though MTP=4 improved by 12–13.7%. I reverted it.

A small [soft acceptance patch](https://github.com/jinanzhi/igpu-moe-speculative-opt/blob/v0.1.0/patches/soft-accept.patch) compares candidate probabilities on the host without adding a GPU op. Above the default confidence cutoff (p_max > 0.75), verification stays strict. Below it, soft acceptance can change the sampling distribution. Has anyone measured a similar reversal between draft lengths on other integrated GPUs?

<details>
<summary>Throughput and reproducibility</summary>

- Qwen3.6-35B-A3B coding, MTP=2, γ=0.35 — 14.71 → 18.04 tokens/s (+22.6%).
- G4-MeroMero-26B-A4B literary writing — 15.10 → 18.39 tokens/s (+21.8%). Coding gained about 1%.
- Inkling-2-Mini with DSpark and CPU TOP_K fallback to avoid an unaligned TOP_K view — 9.22 → 9.91 tokens/s (+7.5% for the full configuration). See #33228.

[Methods, workload tables and patches](https://github.com/jinanzhi/igpu-moe-speculative-opt/tree/v0.1.0)

</details>

_Written with OpenAI Codex and reviewed with Gemini_
