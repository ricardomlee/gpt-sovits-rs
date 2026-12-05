# 用 Docker 跑出第一段语音（Linux x86_64）

[中文主页](../README.zh-CN.md) · [生产部署指南](DEPLOYMENT.md) · [模型与音色指南](MODELS.md)

这套一键示例使用官方验收通过的最新 CPU 镜像（[`latest`](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest)）在本机 **`9881`** 端口启动语音服务，并合成与[公开英文样本](../examples/samples/local-assistant-en.wav)同款的 32 kHz WAV 音频。

> [!TIP]
> 如果你使用 Windows、macOS 或希望直接使用原生命令行程序，可以跳过 Docker，按 [Windows 指南](WINDOWS.md) 或 [模型准备指南](MODELS.md#准备公开-v2-演示模型)直接运行。

## 环境要求

- Linux x86_64，已安装 Docker Engine、Compose v2、Git、Bash、`curl` 及 `sha256sum`（或 `shasum`）。
- 至少 **6 GiB** 可用磁盘、**4 GiB** 可用内存（约下载 1.1 GB 公开模型 + CPU 镜像）。
- 可访问 GitHub / GHCR 以及 Hugging Face（或魔搭国内镜像）。

## 三步生成第一段音频

### 1. 准备模型与 Compose 配置

请为演示选择一个**新的空目录**（例如 `~/gpt-sovits-demo`），不要复用已有部署目录：

```bash
git clone https://github.com/ricardomlee/gpt-sovits-rs.git
cd gpt-sovits-rs
bash examples/first-run/prepare.sh "$HOME/gpt-sovits-demo"
```

如需优先从魔搭（ModelScope）下载模型权重，在命令前加上环境变量：

```bash
DEMO_MODEL_SOURCE=modelscope bash examples/first-run/prepare.sh "$HOME/gpt-sovits-demo"
```

脚本会按 [`examples/first-run/models.toml`](../examples/first-run/models.toml) 校验每个文件的 SHA-256 并自动转换为 `safetensors`。

### 2. 启动本机语音服务

```bash
cd "$HOME/gpt-sovits-demo"
docker compose up -d --wait --wait-timeout 900
export TTS_URL="http://127.0.0.1:${DEMO_PORT:-9881}"
```

### 3. 发送请求并试听

```bash
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  --data-binary @request.json \
  --output first.wav
```

打开 `first.wav`，你将听到：

> *The rain has stopped. We can walk home by the river.*

想换一句自己的英文？直接传 JSON 或修改 `request.json`：

```bash
curl --fail-with-body --max-time 300 "$TTS_URL/tts" \
  -H 'Content-Type: application/json' \
  -d '{"voice":"demo","text":"The backup is complete."}' \
  --output reply.wav
```

## 换成自己的声音

在演示目录的 `voices/` 下新建音色文件夹（放入 3–10 秒清晰录音与逐字稿，步骤见 [添加音色](DEPLOYMENT.md#添加音色)），无需重启即可通过相同 `$TTS_URL` 调用中文或英文合成。

用完后在演示目录执行 `docker compose down` 即可停止服务；已下载和转换好的模型会完整保留在本地。

## 常见问题速查

| 现象 | 解决方法 |
| --- | --- |
| `permission denied` / Docker 未启动 | 确认当前用户能直接运行 `docker info`（脚本会在下载前检查）。 |
| 下载中断或超时 | 回到仓库目录重跑 `prepare.sh`，已校验通过的文件会自动复用。 |
| `Checksum mismatch` | 不要跳过校验；删除报错提示的缓存文件后重试。 |
| `Refusing nonempty directory` | 换一个新目录，避免覆盖已有部署。 |
| `Preparation already running` | 确认没有并发运行的脚本；若上次被强杀，删掉空 `.prepare-lock` 目录后重试。 |
| 端口 `9881` 被占用 | 启动前执行 `export DEMO_PORT=9882`，后续 `TTS_URL` 会自动跟随。 |
| 启动超时或容器退出 | 在演示目录查看 `docker compose logs --tail 100` 与内存限额。 |
| `curl` 返回非 2xx | `--fail-with-body` 会中止写入，切勿把错误 JSON 当成 WAV 播放。 |

---

准备正式长期运行或启用 NVIDIA GPU？继续阅读 [生产部署指南](DEPLOYMENT.md) 与 [模型与音色指南](MODELS.md)。
如果卡在某一步，欢迎提交 [首次试用反馈](https://github.com/ricardomlee/gpt-sovits-rs/issues/new?template=first-run.yml)（请勿上传私人录音、模型或密钥）。
