# 推理性能

本页提供复测方法和已保存的报告。结果以每份报告记录的提交、模型、设备和输入为准。

最近一次[1.3.4 与 1.3.3 的 Sun CUDA 对照](benchmarks/v1.3.4-sun-cuda.md)中，RTX 4060 Ti 上的 60 次热推理由 36.03 秒缩短到 29.09 秒；两版均生成 273.2 秒音频。

## 当前推理路径

- GPT 和 SoVITS 使用 F32。`--half` 目前不会启用完整半精度推理。
- `--mode auto` 在 CUDA F32 上选择 `cuda-graph`，其他设备选择 `kv`。
  `GPT_SOVITS_DISABLE_CUDA_GRAPH=1` 可让 auto 选择 KV。
- 每个分句先生成一个 token，再用静态 KV 解码 11 步，到首次允许结束符（EOS）的采样。
  仍需继续时使用 CUDA Graph。每个 GPT 模型缓存最近使用的一个容量档，首次捕获校验 logits，
  校验失败后使用 eager KV。
- 服务复用常驻模型和参考特征缓存。多音色缓存容量、队列及预加载见 [HTTP API](API.md)。

## 发布前本地 GPU 报告

每次打 tag 前，对候选提交运行一次。需要 CUDA 工具链、模型和可用的本地音色；
模型转换与 SV 配置见 [模型指南](MODELS.md)。基准在独立进程中运行，现有容器保持原样。
尽量避开其他 GPU 工作；同时运行的服务即使空闲也会占显存，需在验收记录中说明。

```bash
cargo build --locked --release --features cuda --example gpu_benchmark
mkdir -p outputs/gpu-benchmark
target/release/examples/gpu_benchmark \
  --voice sun --voices-dir voices --models-dir models \
  --build-label 'release; cuda' \
  --output-dir "outputs/gpu-benchmark/$(date -u +%Y%m%dT%H%M%SZ)"
```

`sun` 是本机音色示例，不随仓库提供。换成自己的 voice ID，并为历次发布固定同一组模型、
参考音频、文本和 SV。目录必须是新的，父目录需存在。构建后立即运行，保留提交与工作区状态；
报告中的 Git、Rust 和 nvcc 信息来自运行时环境，`build-label` 由调用者填写实际构建配置。
可执行文件、Cargo.lock、输入文件和语料均记录 SHA-256。

默认使用 [语音回归语料](../examples/speech_regression/corpus.json)，每项预热 2 次、测量 5 次。
基准读取语料文本，在进程内按音色的分句、语言和采样设置合成，每次尝试均保留。
语料中的 HTTP endpoint/stream 设置由 [发布验收](RELEASE_ACCEPTANCE.md) 工具使用。
`--corpus` 可指定同格式语料，`--mode kv` 可单独测 KV；对照时其他设置必须相同。
需要固定采样对照时，用 `--seeds 11,22,33,44,55` 替代 `--repeats 5`。
每项按相同 seed 顺序测量，JSON 记录 seed 列表和每次尝试实际使用的 seed。
固定 seed 的噪声生成走主机端，与默认随机路径分别测量和比较。
缺少 BERT、HuBERT、v2Pro 的 SV、CUDA，或波形检查失败时返回非零状态。

输出包括：

- `report.json`：元数据、模型加载/参考预加载耗时、所有尝试及逐项 min/median/max、RTF。
- `report.md`：可直接阅读的汇总；失败或测量次数不全的项不产生性能摘要。
- `inference.log`：模型加载、生成和 Graph 回退等诊断日志。
- WAV 和 `asr.jsonl`：保留预热及正式样本，ASR 清单只包括正式测量样本。

`signal_checks_passed` 记录静音、削波、非有限值等波形检查结果。语音完整性通过固定 ASR
模型和试听检查，步骤见 [语音回归流程](RELEASE_ACCEPTANCE.md#speech-regression)。
模型、参考音频和私人生成内容留在本地；对外发布报告前审查文本、音色名和元数据。

## 指标定义

| 指标 | 测量边界 |
| --- | --- |
| 热推理耗时 | 模型/参考已加载，从调用 Pipeline 到拿到主机内存中的完整 AudioBuffer；含文本前端、分段和拼接，不含保存 WAV、质量检查、HTTP 排队 |
| 加载/预加载 | 单独记录对应函数的墙钟耗时，保留操作系统文件缓存 |
| RTF | 每次推理秒数 / 该次生成音频秒数，再对重复测量汇总；越低越快 |
| HTTP 总耗时 | 包括传输、排队以及可能的模型切换 |
| HTTP TTFB | curl 收到首字节（可能只有响应头）的时间；首段 PCM 到达时间需在客户端另行测量 |
| 阶段日志 | 默认记录 CUDA 异步调用的主机耗时；同步分析方法见下文 |

比较版本时固定 profile、模型、SV、语料、采样和设备。随机采样会改变 token 数及音频长度，
应结合输出完整性、音频时长和多次测量的时延、RTF 判断变化。

## 文本前端微基准

```bash
cargo bench --locked --bench inference_bench -- text_frontend
```

`text_frontend_init` 测量词典已初始化后的前端构建与释放；三个
`text_frontend_process/*` 分别测量中文、英文和中英混读的规范化、G2P、音素编码及
`word2ph` 对齐。首次词典初始化、模型加载和语音推理单独测量。

中文分词器和英文发音词典按进程共享，首次创建前端时初始化，直到进程退出才释放。
后续音色管线复用词典；各前端仍保留独立的规范化、符号表和变调规则。

[2026-11-15 文本前端对照](benchmarks/2026-11-15-text-frontend.md)
记录首次初始化、多管线内存和热文本处理的测量条件及结果。

多音字词表复测在同一 CPU 核心依次运行 A/B/A/B/A。每轮用 50 个 Criterion 样本，
取各组重复测量的中位数。初始化耗时由 79.34 变为 78.99 微秒，
中文由 21.48 降到 18.73，英文由 6.04 降到 5.72，中英混读由 31.16 降到 26.38。

## 已记录的测量

### CUDA Graph 跨句复用（2026-12-05）

RTX 4060 Ti、CUDA 13.2、Candle 0.11.1、WSL2，使用同一 v2Pro + SV 音色。
以 #72 为基线，按上文方法交错跑 A/B/A。发布语料加“好。”“收到。”共 14 项，
每项预热 2 次，使用 11、22、33、44、55 五个固定 seed。三轮各 98 段 WAV 均通过
信号检查并逐字节相同。Graph 在 512 和 1024 两档均通过首次 logits 校验，以不同的预填充长度重复使用。
Compute Sanitizer 的 memcheck 覆盖 6 个分句和 512 → 1024 → 512 两次换档，报告 0 errors。

| 指标 | A1 | B 复用 Graph | A2 |
| --- | ---: | ---: | ---: |
| 70 次热推理累计秒数 | 31.97 | 33.18 | 31.68 |
| “好。”热推理中位数，毫秒 | 148.8 | 135.4 | 144.5 |
| “收到。”热推理中位数，毫秒 | 184.9 | 126.4 | 161.1 |
| 流式段落首个 PCM 样本中位数，毫秒 | 374.1 | 345.8 | 366.2 |
| 流式段落完整响应中位数，毫秒 | 651.5 | 597.1 | 649.6 |
| 整卡显存采样峰值，MiB | 8516 | 8548 | 8484 |

整卡显存以 100 毫秒采样，包含同时驻留的服务。流式测试每轮 30 次计时请求，
相同 seed 的响应字节一致。短句和流式段落更快，完整语料的累计热推理比两轮基线均值长 4.2%。

### CUDA Graph 每步位置更新（2026-11-20）

本轮以[已提前捕获 CUDA Graph 的版本](https://github.com/ricardomlee/gpt-sovits-rs/pull/51)为基线。
Sun 的 24 层共享一个写入位置，16 个注意力头一次更新同一列掩码。
RTX 4060 Ti 上用相同的 16 项语料和 5 个 seed 生成 303.12 秒音频：两轮基线耗时 35.53、35.30 秒；
只共享位置耗时 34.19、34.05 秒，两项都启用耗时 33.12 秒，比基线均值少 6.5%。
含预热的 112 段 WAV 均与两轮基线逐字节一致。极短回复“收到。”从 151.5 到 153.6 毫秒。

同一中文段落用 `/tts/stream` 各测 40 次，新旧服务交错启动。首个 PCM 样本的中位数从 540 降至
509 毫秒，完整响应从 1035 降至 965 毫秒；四组首音对照均缩短，相同 seed 的响应字节一致。

### 提前捕获 CUDA Graph（2026-11-20）

Sun v2Pro + SV，RTX 4060 Ti，F32。对发布语料加测“好。”“收到。”、英文短答和整句，共 16 项。
每项预热 2 次，再用 5 个固定 seed 测量。相同的 303.12 秒音频，旧版、新版、旧版分别耗时
40.72、35.87、40.73 秒；新路径比两轮基线均值少用 11.9%。含预热的 112 段 WAV 均与两轮基线逐字节一致。
极短回复获益较小：“好。”的均值从 155 降到 152 毫秒；仅测这句时，整卡显存采样峰值从 7931 升到 7967 MiB（100 毫秒采样）。

对同一中文段落，客户端从发出 `/tts/stream` 请求计时，到 WAV 头之后收到首个完整 PCM 样本为止。
单轮对照曾从 607 升到 630 毫秒。随后交替启动新旧服务，四组各用相同的 10 个 seed：
四组均缩短，合计中位数从 615 降到 558 毫秒，完整响应从 1181 降到 1055 毫秒；相同 seed 的响应字节一致。

### 发布与专项对照

以下 GPU 报告均使用 Sun v2Pro + SV 和 RTX 4060 Ti。各次采样及验收条件见原报告：

| 报告 | 记录 |
| --- | --- |
| [1.3.4 / 1.3.3 对照](benchmarks/v1.3.4-sun-cuda.md) | A/B/A 共 252 段波形检查通过，60 次热推理累计耗时减少 19.3% |
| [1.3.3 / 1.3.2 对照](benchmarks/v1.3.3-sun-cuda.md) | A/B/A 共 252 段波形检查通过，候选累计耗时比两轮基线均值高 1.06% |
| [1.3.2 / 1.3.1 对照](benchmarks/v1.3.2-sun-cuda.md) | 固定 seed 的 A/B/A 共 252 段波形检查通过，GPU 与 HTTP 共 324 段 ASR 对照通过预设门槛 |
| [CUDA 转置卷积对照](benchmarks/2026-11-16-cuda-transposed-convolution.md) | 完整 A/B/A/B/A 及英文/混读补测，保留波动项；最大 PCM16 差异一个量化步 |
| [1.3.1 / 1.3.0 对照](benchmarks/v1.3.1-sun-cuda.md) | A/B/A 共 252 段波形检查通过，ASR 对照通过预设门槛；保留小数和混读偏差 |
| [1.3.0](benchmarks/v1.3.0-sun-cuda.md) | 候选验收及正式镜像复验；混读单项超限后追加对照，保留全部结果 |
| [SoVITS 通道归一化修复](benchmarks/v1.2.2-layer-norm-fix.md) | 95/96/97-token 边界与完整 HTTP 回归，保留待试听项 |
| [1.2.2 初次验收](benchmarks/v1.2.2-sun-cuda.md) | 失败记录：HTTP 语音对照未通过，用户确认一段乱读 |
| [2026-11-06](benchmarks/2026-11-06-sun-cuda.md) | 早期 84 次波形检查，ASR 异常待试听确认 |

## 定位瓶颈

逐阶段分析会插入同步，不应混入正式耗时报告。CLI 会设置日志过滤器，调试日志需要 `--verbose`：

```bash
GPT_SOVITS_SYNC_PROFILE=1 target/release/gpt-sovits \
  --verbose --device cuda --mode kv --voice sun --voices-dir voices \
  --models-dir models --text '你好，这是一次推理分析。' --output /tmp/profile.wav
```

局部实验工具的测量边界：

| 工具 | 用途与限制 |
| --- | --- |
| `inference_bench` | 文本前端、音频及合成张量微基准；CUDA 张量操作异步执行 |
| `conv1d_cpu_bench` | CPU Conv1d 微基准 |
| `cuda_oxide_candle` | F32 LeakyReLU 融合对照，需先生成实验 PTX；包含分配及主机启动开销 |

[2026 年 7 月记录](history/performance-2026-07.md)保存了早期 KV、半精度和 Graph 数据。
[cuda-oxide 实验](CUDA_OXIDE_EXPERIMENT.md)记录独立工具链、算子对照和推理热点复测。
[混合精度实验](MIXED_PRECISION_EXPERIMENT.md)记录 FP16 掩码故障、BF16 漂移和整套语料的性能对照。
