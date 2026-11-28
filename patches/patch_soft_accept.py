#!/usr/bin/env python3
"""
Phase 1 (Scheme B): High-Entropy Soft-Accept Speculative Decoding Patch for llama.cpp.

Applies zero-overhead sampling-layer soft acceptance to `common/sampling.cpp`,
controlled at runtime via environment variables:
  - LLAMA_SPEC_SOFT_GAMMA (default 0.0 = disabled; recommended 0.35)
  - LLAMA_SPEC_SOFT_PMAX  (default 0.75; keeps low-entropy/code regions strictly lossless)
  - LLAMA_SPEC_SOFT_MINP  (default 0.05; recommended 0.02)

Usage:
  python patch_soft_accept.py /path/to/llama.cpp
"""

import argparse
import sys
from pathlib import Path

HELPER = """
static bool soft_accept_draft_token(
    const llama_token_data_array * cur_p,
    const llama_vocab * vocab,
    llama_token draft_id) {
    static const float gamma = []() {
        const char * v = std::getenv("LLAMA_SPEC_SOFT_GAMMA");
        return v ? std::strtof(v, nullptr) : 0.0f;
    }();
    if (gamma <= 0.0f || !cur_p || cur_p->size == 0) return false;
    if (vocab && llama_vocab_is_eog(vocab, draft_id)) return false;

    static const float pmax_cap = []() {
        const char * v = std::getenv("LLAMA_SPEC_SOFT_PMAX");
        return v ? std::strtof(v, nullptr) : 0.75f;
    }();
    static const float min_p_floor = []() {
        const char * v = std::getenv("LLAMA_SPEC_SOFT_MINP");
        return v ? std::strtof(v, nullptr) : 0.05f;
    }();

    float p_max = 0.0f;
    float p_draft = 0.0f;
    for (size_t k = 0; k < cur_p->size; ++k) {
        const float pk = cur_p->data[k].p;
        if (pk > p_max) p_max = pk;
        if (cur_p->data[k].id == draft_id) p_draft = pk;
    }
    if (p_max <= 0.0f || p_max > pmax_cap) return false;
    return p_draft >= p_max * gamma && p_draft >= min_p_floor;
}

"""

ANCHOR1 = "std::vector<llama_token> common_sampler_sample_and_accept_n(struct common_sampler * gsmpl, struct llama_context * ctx, const std::vector<int> & idxs, const llama_tokens & draft, bool grammar_first) {"
OLD_LOOP1 = """    for (; i < draft.size(); i++) {
        const llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);

        common_sampler_accept(gsmpl, id, true);"""
NEW_LOOP1 = """    for (; i < draft.size(); i++) {
        llama_token id = common_sampler_sample(gsmpl, ctx, idxs[i], grammar_first);
        if (draft[i] != id) {
            const auto * cur_p = common_sampler_get_candidates(gsmpl, true);
            if (soft_accept_draft_token(cur_p, vocab, draft[i])) {
                id = draft[i];
            }
        }

        common_sampler_accept(gsmpl, id, true);"""

OLD_REJ = """        if (q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) {"""
NEW_REJ = """        const llama_vocab * vocab_r = llama_model_get_vocab(llama_get_model(ctx));
        if ((q_x > 0.0f && (p_x >= q_x || uni(gsmpl->rng) < p_x / q_x)) || (!masked && soft_accept_draft_token(cur_p, vocab_r, draft[i]))) {"""


def patch_file(llama_dir: Path) -> None:
    target = llama_dir / "common" / "sampling.cpp"
    if not target.is_file():
        sys.exit(f"Error: {target} not found. Pass the llama.cpp repository root.")
    src = target.read_text(encoding="utf-8")
    if "soft_accept_draft_token" in src:
        print(f"[skip] {target} is already patched.")
        return
    if not (ANCHOR1 in src and OLD_LOOP1 in src and OLD_REJ in src):
        sys.exit(f"Error: Expected anchor blocks not found in {target}. Check llama.cpp version.")
    src = src.replace(ANCHOR1, HELPER + ANCHOR1, 1)
    src = src.replace(OLD_LOOP1, NEW_LOOP1, 1)
    src = src.replace(OLD_REJ, NEW_REJ, 1)
    target.write_text(src, encoding="utf-8")
    print(f"[ok] Patched {target} with Scheme B (High-Entropy Soft-Accept).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Patch llama.cpp common/sampling.cpp with Scheme B soft-accept.")
    ap.add_argument("llama_dir", type=Path, help="Path to llama.cpp repository root")
    args = ap.parse_args()
    patch_file(args.llama_dir.resolve())


if __name__ == "__main__":
    main()
