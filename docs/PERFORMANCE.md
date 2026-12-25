# 性能与基准指南

本页汇总 GPT-SoVITS-RS 在真实硬件上的核心性能表现、复测方法与测量边界。所有数据均绑定到其对应的提交、模型、设备与语料。

## 选择声学模型

优先保留原音质时，使用默认设置。需要降低延迟时，给本地合成命令或客户端加 `--fast`，或在合成请求中传 `"fast": true`。v3 和 v5 Dev 减到 8 步，v4 减到 16 步。v2 系列忽略这个开关。快速档可能改变音色，语速保持不变。

v5 Turbo 连续使用同一音色时，可用快速档复用参考音的注意力键和值。两档都保留 4 步和完整参考窗口。首个快速请求要建缓存，首段可能更晚出声。对比[首次与后续请求的延迟、显存和音质](benchmarks/2026-12-25-turbo-reference.md)。

查看 [v5 Turbo 与 v2ProPlus 的延迟对照](benchmarks/2026-12-25-turbo.md)，可分别核对权重布局和卷积优化的收益。

查看 [v3 到 v5 的 DiT 优化前后对照](benchmarks/2026-12-25-dit.md)，可比较 Colab L4 上的首个 PCM、整段耗时、RTF 和显存。[五款模型同机对照](benchmarks/2026-12-24-models.md)保留了优化前的公开试听样本和发音测试。下方历史数据只适用于对应的 v2 系列测试，不能用于估算 v3 到 v5 的显存。

## 核心性能快照（RTX 4060 Ti · Sun v2Pro + SV · CUDA F32）

| 里程碑 | 测量条件 | 核心指标 | 对比收益 | 详细报告 |
| --- | --- | --- | --- | --- |
| **低显存优化同机对照 (`#96`)** | 同台 NVIDIA L4（24 GiB，v2 公开权重，6 项 × 5 次）；`sm_80` PTX，BF16 BERT + CPU HuBERT/SV + F32 GPT/SoVITS 对比 Python FP16 | 峰值显存 **`1844 MiB`（`1.80 GiB`）**（常驻 `1652 MiB`，加载零尖峰 `1422 MiB`）；30 次累计 **`10.87 s`**（RTF `0.102`）；短句“好。” **`96.0 ms`** | 较优化前的 `14569dd` 省显存 **`1.09 GiB`（-37.7%）** 追平 Python FP16；较 Python 快 **3.23x**、短句快 **6.71x** | [2026-12-13 报告](benchmarks/2026-12-13-pr96-low-vram-l4.md) |
| **与上游 Python `api_v2.py` 同机对照 (`14569dd`)** | 同台 NVIDIA L4（24 GiB，v2 公开权重，6 项语料 × 5 次）；Python 开启 `is_half=True` FP16，Rust 为 F32 CUDA Graph | 30 次累计 **11.02 s**（RTF `0.103`）；短句“好。” **98.5 ms**；冷启动至首句 **2.33 s** | 总耗时快 **3.21x**，短句快 **6.56x**，冷启动快 **8.94x** | [2026-12-12 报告](benchmarks/2026-12-12-python-vs-rust-l4.md) |
| **持久化 CUDA Graph 跨句复用 (`#77`)** | 14 项语料 × 5 seed（70 次热推理，279.12 s 音频） | 累计 **25.98 s**（RTF `0.093`）；短句“好。”中位数 **88.34 ms**；流式首 PCM **109.26 ms** | 较 `#76` 基线缩短 **10.7%** | [2026-12-05 报告](benchmarks/2026-12-05-cuda-graph-reuse.md) |
| **Sun 发布基线 (`896f418`)** | 12 项语料 × 5 seed（60 次热推理，273.20 s 音频） | 累计 **29.09 s**（RTF `0.106`） | 较 `5b58939` 缩短 **19.3%** | [Sun CUDA 历史报告](benchmarks/) |
| **文本前端微基准 (`#74`/`#76`)** | 单核固定 Criterion 50 样本中位数 | 中文 **18.73 µs** · 英文 **5.72 µs** · 混读 **26.38 µs** | 初始化 78.99 µs，词典按进程共享 | [2026-11-15 报告](benchmarks/2026-11-15-text-frontend.md) |
| **CPU 端到端参考 (`896f418`)** | Intel i5-12490F（6 线程），公开英文 v2 句（4.04 s 音频） | 含模型加载共 **9.1–9.2 s** | 零 Python、单二进制直接运行 | [样本复现说明](../examples/samples/README.md) |

## 当前默认推理策略

- **精度与显存分层**：GPT（持久化 CUDA Graph）与 SoVITS 生产推理固定使用 **F32**（FP16/BF16 实测收益未达门槛，见 [混合精度实验](experiments/mixed-precision.md)）；CUDA 上文本编码器 BERT 默认流式加载为 **BF16** 并将输出转回 F32（设 `GPT_SOVITS_BERT_F32=1` 可回退 F32），参考音频前端 HuBERT 与 SV 卸载至 CPU F32，总峰值显存降至约 `1.80 GiB`（与 Python FP16 基本持平）。
- **解码模式**：`--mode auto` 在 CUDA F32 上自动启用持久化 `cuda-graph`，在 CPU 等其他设备启用 `kv`。设置 `GPT_SOVITS_DISABLE_CUDA_GRAPH=1` 可临时回退至 `kv` 做 A/B 对照。
- **跨句工作区复用**：每个分句 Prefill 后即从第 1 个解码步回放 Graph，最多缓存 3 个常用容量档（上限 2,560 KV 位置 / 240 MiB），兼顾短句首音与显存可控。原理见 [架构导读](ARCHITECTURE.md)。

---

## 运行本地 GPU 基准

每次重要优化或发版前，建议在安静的 CUDA 主机上使用固定音色与语料运行独立基准进程：

```bash
cargo build --locked --release --features cuda --example gpu_benchmark
mkdir -p outputs/gpu-benchmark
target/release/examples/gpu_benchmark \
  --voice sun --voices-dir voices --models-dir models \
  --build-label 'release; cuda' \
  --output-dir "outputs/gpu-benchmark/$(date -u +%Y%m%dT%H%M%SZ)"
```

常用参数与注意事项：
- 把 `sun` 换成你本机的音色 ID；输出目录必须是新目录。
- 默认读取 [`examples/speech_regression/corpus.json`](../examples/speech_regression/corpus.json)，每项预热 2 次、正式测量 5 次；可用 `--corpus` 替换语料，或用 `--mode kv` 单独测动态 KV。
- 做固定采样 A/B 对比时，使用 `--seeds 11,22,33,44,55` 替代 `--repeats 5`（注意固定 seed 的声学噪声在主机端生成，应与默认随机基线分开比较）。
- 产物包含 `report.json`、`report.md`、`inference.log`、全部 WAV 与 `asr.jsonl`。公开报告前请脱敏检查，切勿提交私人模型或录音。

## 运行文本前端微基准

```bash
cargo bench --locked --bench inference_bench -- text_frontend
```

`text_frontend_init` 测量词典就绪后的前端构造开销，`text_frontend_process/*` 测量中文、英文和中英混读的规范化、G2P 与 `word2ph` 对齐。

## 阶段耗时定位

需要拆分文本前端、BERT、GPT 与 SoVITS 的真实 GPU 耗时时，临时开启同步分析（**会插入 CUDA 同步，切勿混入正式延迟报告**）：

```bash
GPT_SOVITS_SYNC_PROFILE=1 target/release/gpt-sovits \
  --verbose --device cuda --mode kv --voice sun --voices-dir voices \
  --models-dir models --text '你好，这是一次推理分析。' --output /tmp/profile.wav
```

## 指标边界说明

| 指标 | 包含范围 | 不包含 |
| --- | --- | --- |
| **热推理耗时** | 模型与参考已加载，从调用 `Pipeline` 到主机内存拿到完整 `AudioBuffer`（含文本前端、分句与拼接） | 写 WAV、波形质检、HTTP 排队 |
| **RTF** | 单次热推理秒数 ÷ 该次生成音频秒数（越低越快） | 冷加载耗时 |
| **HTTP TTFB** | `curl` 收到 HTTP 响应头的时刻 | 流式首个可播放 PCM 样本需在客户端单独计时 |
| **阶段日志（默认）** | CUDA 异步提交的主机侧耗时 | 精确 GPU 内核耗时需加 `GPT_SOVITS_SYNC_PROFILE=1` |

---

## 历史基准与实验归档

- **专项基准**：
  - [PR #96 低显存优化同机对照（2026-12-13，NVIDIA L4）](benchmarks/2026-12-13-pr96-low-vram-l4.md)
  - [与上游 Python `api_v2.py` 同机对照（2026-12-12，NVIDIA L4）](benchmarks/2026-12-12-python-vs-rust-l4.md)
  - [CUDA Graph 跨句复用（2026-12-05，#77）](benchmarks/2026-12-05-cuda-graph-reuse.md)
  - [CUDA Graph 提前捕获与位置更新（2026-11-20，#51/#52）](benchmarks/2026-11-20-cuda-graph-capture.md)
  - [CUDA 转置卷积（2026-11-16）](benchmarks/2026-11-16-cuda-transposed-convolution.md)
  - [文本前端共享词典（2026-11-15）](benchmarks/2026-11-15-text-frontend.md)
- [各次发布的 Sun CUDA 对照和 SoVITS 通道归一化边界报告](benchmarks/) · [2026-11-06](benchmarks/2026-11-06-sun-cuda.md) · [2026-07 历史测量](history/performance-2026-07.md)
- **工程实验结论**：
  - [FP16 / BF16 混合精度实验](experiments/mixed-precision.md)
  - [cuda-oxide 自定义算子实验](experiments/cuda-oxide.md)

检查语音时，除转写错误率外也要查看每段的 `metrics.json`。`speech_regression capture` 会记录最长连续低音量时长 `longest_quiet_s`，连续至少 3 秒低于 −40 dBFS 会标记异常。

完整的发布前验收（含 HTTP 语音回归与离线 ASR 门槛）见 [`agents/RELEASE_RUNBOOK.md`](../agents/RELEASE_RUNBOOK.md)。
