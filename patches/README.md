# Applying the patches

For Proficiency Studio, use the [combined patch and verification guide](STUDIO.md). The steps below cover the historical experiment.

Use the pinned checkout in the [build guide](../README.md). The commands assume the repository root as the working directory.

- `soft-accept.patch` updates `common/sampling.cpp`. Set `LLAMA_SPEC_SOFT_GAMMA` to 0 to disable soft acceptance.
- `cvec-project.patch` adds per-layer projection. In `--cvec-mode project` pass exactly one control vector. Alpha must be in [0, 1]. The loader normalizes each nonzero direction and applies the strength once. The operation is `x - alpha * dot(x, d) * d` for unit d. Default `add` retains signed scaling.
- For a CPU draft sampling fallback, use upstream `--no-spec-draft-backend-sampling`. The old forced fallback has been retired.

## Using a projected vector

```text
--cvec-mode project --control-vector-scaled control_vectors/example.gguf:0.8
```

Choose a compatible model and vector. Relative paths avoid ambiguity with Windows drive letters. Use `--control-vector-layer-range START END` to restrict layers. The flags above are additional server arguments.

On Windows, build shared libraries in a short ASCII path using Visual Studio 2022 x64 Developer PowerShell, CMake, Ninja and the Vulkan SDK. Run `.\\rebuild.ps1` instead of the two cmake commands in the main guide. This leaves the installed engine untouched. Use `python check_projection.py <build-directory-containing-bin> ./llama.cpp` with the resulting Ninja build. The test compiles the graph expression extracted from the source, compares it with a double-precision reference and fails if maximum absolute error exceeds 1e-4. It requires no model files.

When updating llama.cpp, apply patches in a fresh checkout and stop on conflicts. Rebuild the server and all companion libraries into a new folder. Check device selection, ordinary chat, quality and throughput with and without the vector, then test your actual draft model before switching directories.
