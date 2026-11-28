#!/usr/bin/env python3
"""
Phase 2 (Scheme A v1 - FALSIFIED / EXPERIMENTAL ONLY): MoE Expert-Affinity Coalescing.

NOTE: Kept strictly for negative-result reproducibility. On Intel Arc 130T Vulkan UMA,
injecting per-layer routing graph ops adds ~240 small Vulkan kernel launches/barriers per step,
causing net throughput regression (-6% to -27%) at MTP=2. Do NOT apply to production builds.

Usage:
  python patch_moe_coalesce_v1.py /path/to/llama.cpp
"""

import argparse
import sys
from pathlib import Path

ANCHOR = """    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {"""

PATCH = """    // Phase 2 (Scheme A v1 - Experimental): Expert-Affinity Coalescing for speculative verification batches
    static const float moe_coalesce_alpha = []() {
        const char * v = std::getenv("LLAMA_MOE_COALESCE_ALPHA");
        return v ? std::strtof(v, nullptr) : 0.0f;
    }();
    if (moe_coalesce_alpha > 0.0f && selected_experts_in == nullptr && n_tokens >= 2 && n_tokens <= 8) {
        ggml_tensor * anchor = ggml_view_2d(ctx0, selection_probs, n_expert, 1, selection_probs->nb[1], 0);
        ggml_tensor * boost  = ggml_scale(ctx0, anchor, moe_coalesce_alpha);
        selection_probs = ggml_add(ctx0, selection_probs, boost);
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {"""


def patch_file(llama_dir: Path) -> None:
    target = llama_dir / "src" / "llama-graph.cpp"
    if not target.is_file():
        sys.exit(f"Error: {target} not found. Pass the llama.cpp repository root.")
    src = target.read_text(encoding="utf-8")
    if "moe_coalesce_alpha" in src:
        print(f"[skip] {target} is already patched.")
        return
    if ANCHOR not in src:
        sys.exit(f"Error: Anchor not found in {target}.")
    target.write_text(src.replace(ANCHOR, PATCH, 1), encoding="utf-8")
    print(f"[ok] Patched {target} with experimental Scheme A v1.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Apply experimental (falsified) Scheme A v1 patch to llama.cpp.")
    ap.add_argument("llama_dir", type=Path, help="Path to llama.cpp repository root")
    args = ap.parse_args()
    patch_file(args.llama_dir.resolve())


if __name__ == "__main__":
    main()
