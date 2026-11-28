#!/usr/bin/env python3
"""
Phase 3: Intel Arc Vulkan 64-Byte Alignment Crash Fix for DSpark Draft Models in llama.cpp.

Root cause:
  When running a DSpark drafter on Intel Arc Vulkan (`minStorageBufferOffsetAlignment = 64`)
  with a target vocabulary whose size is not divisible by 16 (e.g. Inkling-2-Mini n_vocab=200058,
  200058 * 4 = 800232 bytes, 800232 % 64 = 40), offloading the draft `top_k(10)` backend sampler
  via `llama_set_sampler(ctx_dft, ...)` triggers a fatal assertion in `ggml-vulkan.cpp:6464`:
      GGML_ASSERT(allow_misalign || misalign_bytes == 0) failed
      name=logits_seq_0_1 (reshaped), type=f32, view_offs=800232, misalign=40, align=64, uma=1

Fix:
  Disables backend sampler offloading for `ctx_dft` in `common/speculative.cpp` so draft `top_k`
  runs on CPU (<0.2 ms), while keeping 100% of the DSpark neural network layers on Vulkan (`-ngld 99`).

Usage:
  python patch_dspark_vk_fix.py /path/to/llama.cpp
"""

import argparse
import re
import sys
from pathlib import Path

MARKER = "DSPARK_VK_64B_ALIGN_FIX"
PATTERN = re.compile(r"([ \t]*)(llama_set_sampler\s*\(\s*ctx_dft\b[^;]*;)")


def patch_file(llama_dir: Path) -> None:
    target = llama_dir / "common" / "speculative.cpp"
    if not target.is_file():
        sys.exit(f"Error: {target} not found. Pass the llama.cpp repository root.")
    src = target.read_text(encoding="utf-8")
    if MARKER in src:
        print(f"[skip] {target} is already patched.")
        return

    def repl(m: re.Match) -> str:
        indent, stmt = m.group(1), m.group(2)
        return f"{indent}if (false) {{ {stmt} }} // {MARKER}: keep draft top_k on CPU to avoid Vulkan 64B view misalign"

    new_src, count = PATTERN.subn(repl, src)
    if count == 0:
        sys.exit(f"Error: No `llama_set_sampler(ctx_dft, ...)` call sites found in {target}.")
    target.write_text(new_src, encoding="utf-8")
    print(f"[ok] Patched {count} `llama_set_sampler(ctx_dft, ...)` site(s) in {target}.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Fix Intel Arc Vulkan 64B alignment crash for DSpark drafters in llama.cpp.")
    ap.add_argument("llama_dir", type=Path, help="Path to llama.cpp repository root")
    args = ap.parse_args()
    patch_file(args.llama_dir.resolve())


if __name__ == "__main__":
    main()
