# Hermes Agent 接入实测：中文长文本合成

2026 年 12 月，Hermes 在 ARM64 手机的 chroot 中调用 `POST /v1/audio/speech`，用 `taoyin`、`diana-*` 和 `Carol-*` 等音色朗读中文。推理在 RTX 40 系显卡（Ada，`sm_89`）上运行，`mode=auto` 使用 CUDA Graph。下文耗时来自这次部署，字段和默认值按仓库 `c3136a7` 核对。

**长文本显式传 `split_sentences=true`。** 如果客户端只能发标准 OpenAI 字段，就在所用音色的 `voice.json` 中设 `"split_sentences": true`。服务依次采用请求值、音色配置、内置默认值。内置值是 `true`，但实测的 `taoyin` 配置为 `false`，省略字段会让整篇文本共用一个分块的生成额度。

## 发起请求

1. 在 Agent 所在环境中，将 `TTS_URL` 设为可达的服务地址。下面的回环地址适用于本机服务或已建立端口转发的手机。服务若启用了鉴权，先将同一密钥导出为 `GPT_SOVITS_API_KEY`。确认列表中有目标音色，再用它的完整名称替换示例中的 `taoyin`。

   ```bash
   export TTS_URL=http://127.0.0.1:9880
   curl -fsS "$TTS_URL/health"
   curl -fsS -H "Authorization: Bearer ${GPT_SOVITS_API_KEY:-local}" "$TTS_URL/voices"
   ```

2. 用 curl 或 Python SDK 发同一个请求。先选 WAV，便于检查时长。日常需要 MP3 时，将 `response_format` 和输出文件扩展名一起改成 `mp3`。

   ```bash
   curl -fsS "$TTS_URL/v1/audio/speech" \
     -H "Authorization: Bearer ${GPT_SOVITS_API_KEY:-local}" \
     -H 'Content-Type: application/json' \
     -d '{"model":"tts-1","voice":"taoyin","input":"今天下午我们在图书馆门口集合。请记住最后一句，集合时间是三点。","response_format":"wav","split_sentences":true,"sentence_gap_ms":40}' \
     -o reply.wav
   ```

   官方 Python SDK（`openai` 包）的 `extra_body` 会把扩展字段放入请求 JSON 的顶层。这些字段都可选，只发送标准字段的客户端也能使用同一端点。[SDK 的 speech.create 参数](https://github.com/openai/openai-python/blob/main/src/openai/resources/audio/speech.py)

   ```python
   import os
   from openai import OpenAI

   client = OpenAI(
       base_url=os.environ["TTS_URL"].rstrip("/") + "/v1",
       api_key=os.environ.get("GPT_SOVITS_API_KEY") or "local",
   )
   with client.audio.speech.with_streaming_response.create(
       model="tts-1",
       voice="taoyin",
       input="今天下午我们在图书馆门口集合。请记住最后一句，集合时间是三点。",
       response_format="wav",
       extra_body={"split_sentences": True, "sentence_gap_ms": 40},
   ) as response:
       response.stream_to_file("reply.wav")
   ```

3. 保存后用 FFmpeg 自带的 `ffprobe` 检查 WAV，再听一句已知的结尾。HTTP 200 只说明服务返回了音频。

   ```bash
   ffprobe -v error -show_entries format=duration,size -of default=noprint_wrappers=1 reply.wav
   ```

   实测 264 字中文关闭分句时，接口成功返回，末尾缺失。默认 `max_tokens=500` 是**每块**的语义 token 上限，常速 `speed=1.0` 下每秒 25 个 token，500 个正好是 **20.000 秒**。在这个配置下，Agent 收到未分句长文的 `duration=20.000000` 就应按截断处理，开启分句重新合成。对应的 `size=1280044` 只适用于该 WAV（44 字节文件头，加 20 秒 × 32,000 个采样/秒 × 单声道 × 2 字节）。使用 MP3 时可看响应头 `x-tts-duration-s`。更改语速或 token 额度后，触顶时长也会变化。

## 分句与中文停顿

开启分句后，服务端按句切块，每块独立生成，再按原顺序拼接。默认 `sentence_fade_ms=8`，在每块已有的首尾采样上淡入、淡出。`sentence_gap_ms` 控制相邻两块间额外插入的静音，默认 120 ms。中文连续叙述可先试 **0～40 ms**，即使设为 0，各块语音本身仍可能带停顿。

| Hermes 实测 | 完整音频时长 | 从请求到收到完整文件 |
| --- | --- | --- |
| 108 字中文，开启分句 | 24.12 秒，末句完整 | 3.5 秒 |
| 同一文本，`sentence_gap_ms=0` | 22.64 秒 | — |
| 同一文本，`sentence_gap_ms=40` | 21.08 秒 | — |

后两次把间隔从 0 调到 40 ms，成品反而短了 1.56 秒。若有 N 个分块，且每块生成的语音相同，拼接只会让总时长增加 `(N − 1) × 40` ms。默认未设 `seed` 时，GPT 采样可能生成不同数量的 token。这组记录无法单独量出静音的影响。复测可在两次请求里传相同的 `seed`，固定文本、音色、语速和运行环境，只改 `sentence_gap_ms`。

## 新增音色与预热

在宿主机的 `voices/<音色名>/` 放好 `voice.json` 和它引用的文件，再请求 `GET /voices`。每次查询都会重新扫描目录，带有 `voice.json` 的新音色立即可见，无需重启。列表只确认目录已被发现，再用新音色试合成一句，才能确认模型和参考音频可用。

预热后，Hermes 合成 17 字中文，约 **0.5～0.75 秒**收到完整 MP3。冷启动后首次使用音色略慢。启动时可用 `--preload-voices taoyin` 提前加载模型和参考特征，多个音色用英文逗号分隔。

`--max-cached-pipelines` 默认是 2。缓存按 GPT 和 SoVITS 模型路径组合计数，共用同一对权重的音色可以复用一个 pipeline。设为 1 时，轮流请求两对不同权重会反复淘汰、重新加载。高频切换时按常用模型组合数和可用显存调大容量，可从 `GET /status` 的 `pipeline_evictions` 观察是否仍在淘汰。

## 在 Ada 主机上升级 Docker 容器

在有 NVIDIA 驱动和 Docker GPU 支持的服务端操作。以下命令假设当前目录是仓库根目录，已有可用的 `models/`、`voices/` 和可写的 `outputs/`。示例容器名为 `gpt-sovits-rs`。升级前确认原部署的端口、挂载、鉴权环境和启动参数，重建时沿用。首次部署直接执行第 1、3、4 步。

1. 先构建带新标签的镜像，成功后再停旧服务。这里针对 Ada 指定 89，`Dockerfile.cuda` 自带的通用默认值是 75。

   ```bash
   IMAGE="gpt-sovits-rs:ada-$(git rev-parse --short HEAD)"
   docker build -f Dockerfile.cuda --build-arg CUDA_COMPUTE_CAP=89 -t "$IMAGE" .
   ```

2. 停止并重命名旧容器，保留原镜像和启动配置供回滚。

   ```bash
   BACKUP="gpt-sovits-rollback-$(date +%Y%m%d-%H%M%S)"
   docker stop -t 45 gpt-sovits-rs && docker rename gpt-sovits-rs "$BACKUP"
   ```

3. 用第 1 步的新标签和原部署参数启动。以下是本机回环端口的示例，模型和音色只读挂载，输出目录可写。启用鉴权的部署须先在宿主机导出原有密钥，以便 `-e GPT_SOVITS_API_KEY` 传入容器。

   ```bash
   docker run -d --name gpt-sovits-rs --restart unless-stopped --gpus all \
     -p 127.0.0.1:9880:9880 -e GPT_SOVITS_API_KEY \
     -v "$PWD/models:/app/models:ro" -v "$PWD/voices:/app/voices:ro" \
     -v "$PWD/outputs:/app/outputs:rw" "$IMAGE" \
     --http --device cuda --models-dir /app/models --voices-dir /app/voices \
     --max-cached-pipelines 2 --preload-voices taoyin
   ```

4. 从 Agent 端重跑[请求示例](#发起请求)。依次确认 `/health` 返回 `OK`、`/voices` 列出目标音色、试合成的 WAV 能播放到末句。需要回滚时，先停止新容器并将它改为未占用的名称，再执行 `docker rename "$BACKUP" gpt-sovits-rs` 和 `docker start gpt-sovits-rs`，重复这三项验证。

## 故障速查

| 症状 | 处理 |
| --- | --- |
| 日志出现 `CUDA_ERROR_UNKNOWN` | 本次部署用 `docker restart gpt-sovits-rs` 恢复。等服务就绪后再试合成一句。 |
| `/health` 返回 `OK`，目标音色合成失败 | 用 `docker logs --tail 200 gpt-sovits-rs` 查看该次请求的模型加载错误，核对权重和参考文件在容器中的路径及挂载。 |
| 未分句长文的 WAV 恰好 20.000 秒，末句缺失 | 按单块触顶处理，日志可查 `reached max_tokens`。显式开启分句重试。若个别分块仍触顶，把对应长句拆短再合成。 |
