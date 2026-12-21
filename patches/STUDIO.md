# Proficiency Studio · Windows x64 / Vulkan

[熟练度系统](https://github.com/jinanzhi/proficiency-studio) 和这里编译的是同一套 llama.cpp 推理后端。普通聊天可以用官方包。想热切控制向量、组合风格与投影、按需映射视觉权重或给长工具调用保留早期 KV 检查点，再编译这一版。

Use the official binaries for ordinary chat. Build this variant for vector switching, mixed projection and style, on-demand CPU mapping of vision weights, or early KV checkpoints in long tool sessions.

## 选择版本 · Choose a baseline

| Source | Patch | Scope |
|---|---|---|
| [ca717f3](https://github.com/ggml-org/llama.cpp/commit/ca717f3052fc52acb9c0849df901ced6dab34150) | [studio.patch](studio.patch) | Current Studio build. Also applies to [681ace6](https://github.com/ggml-org/llama.cpp/commit/681ace6c65a042fbd1e29c56ed53346ef83c06df). |
| [56354d9](https://github.com/ggml-org/llama.cpp/commit/56354d960f6da37d0de1d52f3cc5254b24298423) | [Arc experiment](arc-qwen4-combo.patch) | Separate Qwen4 / Intel Vulkan experiment. Patch application checked on this revision only. |

通用补丁一次应用，已含软接受、投影和视觉改动。旧版 Arc 专项实验依赖旧着色器接口，单独保留。DSpark 的 CPU 采样回退直接用官方 `--no-spec-draft-backend-sampling`。

Apply the Studio patch once to a clean tree. It includes soft acceptance and projection. Keep the old Arc experiment on its own revision. Upstream supports `--no-spec-draft-backend-sampling` for CPU draft sampling.

## 编译 · Build

安装 Git、VS 2022 C++ 桌面开发、CMake、Ninja、Python 3.12 和 [Vulkan SDK](https://vulkan.lunarg.com/sdk/home#windows)。在短英文路径下打开 x64 Developer PowerShell。首次构建会下载 Shaderc 依赖。

Use x64 Developer PowerShell with Git, VS 2022 Desktop development with C++, CMake, Ninja, Python 3.12 and Vulkan SDK. Choose a short ASCII path. The first build fetches Shaderc dependencies.

```powershell
git clone https://github.com/jinanzhi/igpu-moe-speculative-opt.git
cd igpu-moe-speculative-opt
git init llama.cpp
git -C llama.cpp fetch --depth 1 https://github.com/ggml-org/llama.cpp.git ca717f3052fc52acb9c0849df901ced6dab34150
git -C llama.cpp checkout --detach FETCH_HEAD
$patch = (Resolve-Path patches/studio.patch).Path
git -C llama.cpp apply --check $patch
if ($LASTEXITCODE) { throw "Check source revision" }
git -C llama.cpp apply $patch
if ($LASTEXITCODE) { throw "Patch failed" }
$env:VSLANG = '1033'
.\rebuild.ps1 -Profile Projection -Jobs 6
```

## 验收与安装 · Test and install

把下方路径替换为构建脚本输出目录和本机 [Qwen3 0.6B Q8_0](https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf)。测试脚本使用独立端口和临时向量，验证前缀复用、错误密钥拒绝、三种向量模式、卸载和恢复。通过后写入与该 DLL 绑定的识别文件。

Replace the example paths with the printed binary folder and the Qwen3 test model. The isolated smoke test checks prefix reuse, session authentication, three vector modes, cache invalidation and baseline recovery. Create the matching capability marker after the test passes.

```powershell
$bin = 'C:\build\b\bin'
py -3.12 check_studio.py "$bin\llama-server.exe" 'C:\models\Qwen3-0.6B-Q8_0.gguf'
if ($LASTEXITCODE) { throw "Smoke test failed" }
(Get-FileHash "$bin\llama-server-impl.dll" -Algorithm SHA256).Hash.ToLowerInvariant() |
    Set-Content -Encoding ascii "$bin\hot-vectors.v1"
```

退出工作台，备份资源目录下的 `apps/llama`，将整个 bin 文件夹复制为新的 `apps/llama`。保留原模型和数据目录。回退时恢复整套旧文件。

Exit Studio, back up `apps/llama` in the resource directory and replace it with the complete tested bin folder. Restore the entire backup to roll back. Keep models and user data in place.

## Runtime behavior

- Studio supplies a process key for `POST /control-vectors` on loopback with `--cache-ram 0`. A busy slot rejects changes. Switching vectors keeps weights loaded and invalidates prior KV. The next request prefills again.
- `PS_KV_PREFIX=1` requests a checkpoint at token 1,024 when checkpointing is available and the prompt exceeds 1,280 tokens. `PS_VISION_MMAP=1` enables eligible CPU mappings.
- `LLAMA_SPEC_SOFT_GAMMA` defaults to zero in the engine. Positive values change draft acceptance and may change generated text. Measure on your model.

## Verify patch compatibility / 验证补丁

Run from the toolkit root with Python 3.10+ and Git. The check uses a temporary index and leaves your checkout and staged changes intact. It checks patch application only.

在工具集根目录运行以下命令（需要 Python 3.10+ 和 Git）。将 llama.cpp 替换为本地仓库路径。脚本使用临时索引逐组检查补丁能否应用，不会修改你的工作区和暂存区。编译与推理验证需另行执行。

```sh
git -C llama.cpp fetch --depth 1 origin ca717f3052fc52acb9c0849df901ced6dab34150 56354d960f6da37d0de1d52f3cc5254b24298423
python check_patches.py llama.cpp
```
