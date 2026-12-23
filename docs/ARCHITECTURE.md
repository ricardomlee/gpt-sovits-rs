# 架构与推理导读

本文面向希望理解 GPT-SoVITS-RS 端到端工作原理的开发者，用最直观的视角梳理“从文本与参考录音到语音波形”的完整数据流。

> [!NOTE]
> 如果你是修改源码的 AI Agent，或需要查阅底层数值契约、CUDA Graph 淘汰阈值、缓存键定义与诊断环境变量，请直接阅读 [`agents/ARCHITECTURE.md`](../agents/ARCHITECTURE.md)。

<p align="center">
  <img src="../assets/pages-architecture.webp" alt="GPT-SoVITS-RS 四阶段本地神经语音合成链路" width="840">
</p>

## 推理链路总览

一次合成请求包含两组输入：
- **音色条件**（参考录音 + 参考逐字稿 + 可选的 v2Pro 说话人向量 SV）：决定“由谁来说、用什么语气”。
- **目标文本**：决定“这次要读什么”。

当同一个音色被连续调用时，参考侧特征会被缓存复用，服务只需重新处理新的目标句子。

```mermaid
flowchart TD
    subgraph Cache["参考特征缓存（每个 Pipeline 最多 16 组）"]
        Ref["参考录音 (WAV)"] --> Hubert["16 kHz + 尾部静音 → HuBERT + VQ"]
        Ref --> STFT["32 kHz → STFT 幅度谱"]
        Ref --> Mel["v3 至 v5 的参考梅尔频谱"]
        Ref --> SV["v2Pro：ERes2NetV2 现算或预计算 SV 向量"]
        Transcript["参考逐字稿"] --> RefText["文本前端 + BERT"]
    end

    Text["目标文本"] --> Frontend["文本前端 + BERT"]
    Frontend -->|"目标音素与对齐特征"| GPT["GPT：自回归预测语义 token"]
    RefText -->|"参考音素与对齐特征"| GPT
    Hubert -->|"参考语义 token"| GPT

    STFT --> RefEnc["SoVITS ref_enc"]
    RefEnc --> Speaker["音色条件"]
    SV --> Speaker

    GPT -->|"目标语义 token"| SoVITS["SoVITS enc_p"]
    Frontend -->|"目标音素"| SoVITS
    Speaker --> SoVITS
    SoVITS --> VITS["v2 系列 → flow → 内置解码器，32 kHz"]
    SoVITS --> CFM["v3 至 v5 → WaveNet → DiT 条件流匹配"]
    Mel --> CFM
    CFM --> BigVGAN["v3 → BigVGAN，24 kHz"]
    CFM --> HiFiGAN["v4 与 v5 → HiFi-GAN，48 kHz"]
    VITS --> Audio["PCM16 波形（整段或流式分句）"]
    BigVGAN --> Audio
    HiFiGAN --> Audio
```

## 五步源码导读

想顺着一次真实的 HTTP 合成请求快速熟悉代码？按这 5 步阅读即可：

| 阶段 | 源码入口 | 关注重点 |
| --- | --- | --- |
| **1. 接收与调度** | [`src/server/handlers.rs`](../src/server/handlers.rs) → [`src/server/pipeline_registry.rs`](../src/server/pipeline_registry.rs) | 音色如何映射到 GPT/SoVITS 权重对？多请求如何在共享 BERT/HuBERT/SV 下通过单槽排队执行？ |
| **2. 提取与缓存参考音色** | [`src/inference/speaker.rs`](../src/inference/speaker.rs) → [`src/models/hubert.rs`](../src/models/hubert.rs) / [`src/models/sv/mod.rs`](../src/models/sv/mod.rs) / [`src/inference/ref_audio.rs`](../src/inference/ref_audio.rs) | 同一段参考录音为何分多条路径（HuBERT 语义提示、SoVITS STFT 声学谱、v2Pro ERes2NetV2 SV 向量）？哪些特征只算一次？ |
| **3. 文本规范化与对齐** | [`src/text_frontend/mod.rs`](../src/text_frontend/mod.rs) → [`src/models/gpt/conditioning.rs`](../src/models/gpt/conditioning.rs) | 数字展开、中文多音字词表、行内注音如何转为音素？`word2ph` 如何把 BERT 隐藏状态精确对齐到每个音素？ |
| **4. GPT 语义生成** | [`src/models/gpt/decode.rs`](../src/models/gpt/decode.rs) → [`src/models/gpt/sampling.rs`](../src/models/gpt/sampling.rs) / [`src/models/gpt/cuda_graph.rs`](../src/models/gpt/cuda_graph.rs) | Prefill 混合注意力掩码如何工作？为什么 CUDA Graph 能跨句复用静态工作区并在异常时安全回退？ |
| **5. v2 系列声学合成** | [`src/inference/mod.rs`](../src/inference/mod.rs) → [`src/models/sovits.rs`](../src/models/sovits.rs) → [`src/models/sovits_decoder.rs`](../src/models/sovits_decoder.rs) | `enc_p`、可逆 `flow` 与内置解码器如何把语义 token 与音色条件还原为 32 kHz 波形？ |

[v3 至 v5 的声学推理](../src/inference/flow_matching/mod.rs)复用语义量化器、参考编码器和 `enc_p`。目标特征经过 WaveNet 和 [DiT](../src/inference/flow_matching/dit.rs) 生成梅尔频谱，交给转换时打包的声码器。v3 和 v4 用上一块的末尾更新参考提示。v5 保留原始参考前缀，只更新尾部 32 帧。采样步数和模型配对见[模型准备指南](MODELS.md#准备-v3-到-v5-模型)。

## 四个核心设计

### 1. 文本前端与多音字处理
- **统一规范化**：G2P 与 BERT 共享同一份规范化文本，数字展开（如 `50%`、`3.140`、`21st`）、日常表达（日期、时间、货币、温度、版本号与连字符号码）和行内注音覆盖通过字符索引对齐，避免词义和读音错位；未以标点结尾的非空参考文本会在规范化与 BERT 之前自动补句末标点（与上游 `TTS.py` 一致），避免参考句尾直接黏连到目标句首。
- **三层中文读音策略**：行内注音 `字[pinyin+声调]`（锁定声调） > 分词上下文多音字词表（[`src/text_frontend/polyphone.rs`](../src/text_frontend/polyphone.rs)，参与变调） > 单字默认拼音。
- **跨语种独立检测与中英混读分段对齐**：参考文本的 `prompt_language` 与目标文本的 `text_language` 相互独立，同一份中文参考录音可以直接朗读英文句子，且不会失效参考缓存。中英混读文本在推理时会按语种切分为连续的中文段与英文段：英文段复用 `convert_english`（保留 `don't` 等缩略词、连字符与 `'s` 所有格清浊音）并采用与上游 GPT-SoVITS 一致的零 BERT 偏置条件，中文段仅将产生音素的字符送入中文 BERT 做精确 `word2ph` 对齐，避免英文 WordPiece 分词或空格导致整句 BERT 特征错位。为保持轻量运行时边界，前端刻意不内置上游式的热词/缩写硬编码表、短英文前置假逗号或神经 OOV 预测；其余混读连读与未收录词发音受限于 v2/v2Pro 音素底座与内嵌 `cmudict.txt`。

### 2. 参考音色的双路径缓存
- **HuBERT 语义路径**：使用 `soxr` 重采样至 16 kHz 并追加短暂静音，在 **CPU（F32）** 上提取参考语音的语义 token 作为 GPT 的前缀提示，并将结果缓存复用（省去约 360 MiB 显存且不参与热推理）。
- **SoVITS 声学路径**：计算 STFT 幅度谱（前 704 个频率 bin）送入 `ref_enc`；如果是 v2Pro 模型，优先加载预计算的 20,480 维 SV 说话人向量，若未提供且已加载 `models/sv/sv.safetensors`（ERes2NetV2）则在 **CPU（F32）** 上现算并缓存（省去约 175 MiB 显存，与离线提取完全一致），同时将计算好的 SoVITS 音色条件 `(ge, ge_enc)` 一并写入音色缓存，后续句子直接复用而无需每句重跑 `ref_enc`。
- **按音色复用**：每个 `Pipeline` 缓存最多 16 组参考特征，连续生成同一音色时省去重复编码。

### 3. 三种 GPT 解码模式与持久化 CUDA Graph

| 模式 | 工作方式 | 适用场景 |
| --- | --- | --- |
| `plain` | 每步重算完整前缀 | 数值对齐与调试对照 |
| `kv` | Prefill 后维护预分配原地写入的 K/V 缓存（`slice_set` 零拷贝追加），每步仅前向 1 个 token | CPU 推理与通用默认路径 |
| `cuda-graph` | 静态 K/V 工作区 + CUDA Graph 回放，大幅降低主机调度开销 | NVIDIA CUDA F32 生产默认（`--mode auto` 自动启用） |

在最新的持久化 CUDA Graph 路径中，Prefill 采样第 1 个 token 后即从**第 1 个解码步**进入 Graph 回放；模型按容量档位（`256` 到 `2048`）维护有界 LRU 工作区缓存（最多 3 档、总计不超过 2,560 个 KV 位置），新档位首次回放会自动与 eager KV 校验误差（`<= 1e-3`），异常时无缝回退。

### 4. 纯 F32 生成器、低显存编码器布局与服务端架构
- **F32 生成器 + 低显存前端**：GPT 与 SoVITS 在生产环境继续保持 **F32** 精度（实测 FP16/BF16 未达收益门槛，详见 [混合精度实验](experiments/mixed-precision.md)）；在 CUDA 上文本编码器 BERT 默认以 **BF16** 流式加载（输出转回 F32 喂给 GPT，设置 `GPT_SOVITS_BERT_F32=1` 可强制 F32），而仅在参考缓存未命中时运行一次的 HuBERT 与 ERes2NetV2 SV 固定在 CPU F32，在零影响热推理延迟的前提下大幅压缩显存。
- **采样率**由当前模型决定。切换音色时，分句间隔、淡入淡出和 WAV 头都使用对应采样率。
- **服务并发模型**：HTTP 服务在多个音色之间共享一套 BERT/HuBERT/SV，对不同微调模型的 GPT/SoVITS 维护有界 LRU 缓存（默认 2 套），所有推理请求经单一槽位串行排队执行，防止显存抖动与 OOM。当客户端中途断开连接（如实时语音对话 barge-in 或浏览器中止请求）时，服务端通过协作式 `CancelToken` 在下一个 GPT 解码步或阶段边界立即中止当前合成并释放推理槽位。

---

下一步：
- 想动手编译和测试？见 [开发与构建指南](DEVELOPMENT.md)。
- 想了解各版本的 GPU 吞吐与首音延迟？见 [性能与基准指南](PERFORMANCE.md)。
- 想调用 CLI、Rust 库或 HTTP 接口？见 [API 参考](API.md)。
