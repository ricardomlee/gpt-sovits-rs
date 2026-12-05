# Windows x64 Packages

Download the CPU or CUDA ZIP from a GitHub Release that includes Windows assets and extract it. Both archives unpack into a `GPT-SoVITS Windows` directory.

| Archive | Contents | Best For |
| --- | --- | --- |
| `windows-x64-cpu-runtime.zip` | CPU engine & HTTP server, weight converter, standalone HTTP client, audio DLLs | CPU synthesis, model conversion, or testing without a supported GPU |
| `windows-x64-cuda-sm89.zip` | CUDA SM 8.9 engine & HTTP server, CPU weight converter, audio DLLs | NVIDIA Ada Lovelace (`sm89`) GPUs such as RTX 4060 / 4060 Ti / 4090 |

> [!IMPORTANT]
> **GPU prerequisites**: Install an up-to-date NVIDIA driver and the [official CUDA Toolkit 12.5.1 for Windows x86_64](https://developer.nvidia.com/cuda-12-5-1-download-archive). The CUDA build loads `cublas64_12.dll`, `cublasLt64_12.dll`, and `curand64_10.dll` from the system (`CUDA_PATH_V12_5\bin`, `CUDA_PATH\bin`, or `PATH`). CPU inference needs no CUDA Toolkit.

- CPU and GPU packages can share a single `models/` and `voices/` directory.
- Verify your download against `SHA256SUMS` from the release page using `Get-FileHash .\your-package.zip`.

---

## 1. Prepare the Public Demo Models

Open PowerShell or Command Prompt inside the extracted `GPT-SoVITS Windows` folder and run:

```powershell
.\prepare-models.cmd
```

This downloads ~1.1 GB of public upstream v2 weights and an English reference clip using Windows `curl.exe`, checks every SHA-256 hash, and converts the checkpoints locally into `demo-data/` (allow ~6 GiB of free disk space).

- **Use ModelScope mirror first** (for faster downloads in Mainland China):
  ```powershell
  .\prepare-models.cmd --modelscope
  ```
- **Offline preparation**: Place the original upstream files matching the paths in `models.toml` inside a folder and run:
  ```powershell
  .\prepare-models.cmd --source-dir "D:\Models\source"
  ```
- **Custom mirror**: Edit the HTTPS URLs in `models.toml` beside the converter while keeping the pinned SHA-256 hashes intact.

*(If you are using the published `v1.3.5` ZIP archive specifically, run `.\download-models.cmd` as noted in the [v1.3.5 release guide](https://github.com/ricardomlee/gpt-sovits-rs/blob/v1.3.5/docs/WINDOWS.md).)*

---

## 2. Synthesize or Start the Local HTTP Server

From inside `GPT-SoVITS Windows`:

| Action | CPU Package | CUDA Package |
| --- | --- | --- |
| Generate your first demo WAV | `.\demo-cpu.cmd` | `.\demo-cuda.cmd` |
| Start HTTP server (`http://127.0.0.1:9881`) | `.\serve-cpu.cmd` | `.\serve-cuda.cmd` |

Press `Ctrl+C` to stop the HTTP server gracefully.

### Using Your Own Models and Voices

Keep `GPT-SoVITS Windows` as your working directory and pass `--models-dir`, `--voices-dir`, and `--voice` explicitly:

```powershell
# Preflight check
.\gpt-sovits.exe --doctor --device cpu --models-dir D:\tts\models --voices-dir D:\tts\voices --voice my_voice

# One-shot synthesis (CPU)
.\gpt-sovits.exe --device cpu --models-dir D:\tts\models --voices-dir D:\tts\voices `
  --voice my_voice --text "The rain has stopped." --output first.wav
```

For CUDA inference, call `.\cuda-sm89\gpt-sovits.exe --device cuda` with the exact same arguments.

---

## Package Provenance & Licenses

- **Public demo weights**: [`lj1995/GPT-SoVITS`](https://huggingface.co/lj1995/GPT-SoVITS/tree/1cdb10a4f2b13b3e8103b873c4c70c9d54d92c85) (see the upstream [model card](https://huggingface.co/lj1995/GPT-SoVITS/blob/1cdb10a4f2b13b3e8103b873c4c70c9d54d92c85/README.md) for license terms).
- **Public reference clip**: `LJ001-0001` from [LJ Speech 1.1](https://keithito.com/LJ-Speech-Dataset/), read by Linda Johnson and aligned by Keith Ito.
- **Audio libraries**: Replaceable DLLs (`soxr.dll`, `libmp3lame.dll`) are bundled alongside the binaries; source archives, patches, and license notices are included under `licenses/` and `THIRD_PARTY.md`.
