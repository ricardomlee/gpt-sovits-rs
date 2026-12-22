# GPT-SoVITS-RS 文档中心

> [!NOTE]
> 本目录（`docs/`）专注于**面向人类读者的清晰指南与参考**。
> 面向编码 Agent、发布自动化和 AI 助手接入的机器规范独立存放在 [`agents/`](../agents/README.md)（入口：[`AGENTS.md`](../AGENTS.md)）。

## 1. 快速上手与准备模型

| 你想做什么 | 推荐阅读 | 语言 |
| --- | --- | --- |
| 了解项目、试听或选入口 | [中文主页](../README.zh-CN.md) · [English README](../README.md) | 中 / EN |
| 零模型在 Linux 用 Docker 跑出第一句 | [Docker 首次运行指南](FIRST_RUN.zh-CN.md)（端口 `9881`） | 中文 |
| 在 Windows 运行 CPU 或 CUDA 包 | [Windows x64 使用指南](WINDOWS.md) | EN |
| 下载公开权重、转换官方或自训练 v2 / v2Pro 模型 | [模型与音色准备指南](MODELS.md) | 中文 |
| 查看公开音频样本来源与复现参数 | [公开样本说明](../examples/samples/README.md) | EN |
| 在桌面浏览器运行 WebAssembly 语音实验 | [Wasm 实验指南](../experiments/wasm-sovits/README.md#prepare-a-voice) | EN |

## 2. 部署与接口参考

| 你想做什么 | 推荐阅读 | 语言 |
| --- | --- | --- |
| 按硬件选型、正式部署 CPU / CUDA / 原生服务、管理多音色 | [生产部署指南](DEPLOYMENT.md)（默认端口 `9880`） | 中文 |
| 查阅 CLI 参数、Rust Library 与全部 HTTP 接口 | [API 参考](API.md) | EN |
| 在脚本或命令行里轻量调用远程 HTTP 服务 | [HTTP 客户端说明](../client/README.md) | EN |
| 让 AI 助手 / Hermes 调用语音服务 | [语音 API 接入规范（中文）](../agents/VOICE_API_PLAYBOOK.zh-CN.md) · [English](../agents/VOICE_API_PLAYBOOK.md) | 中 / EN |

## 3. 架构、性能与开发

| 你想做什么 | 推荐阅读 | 语言 |
| --- | --- | --- |
| 理解 Rust 端到端推理链路与 5 步源码导读 | [架构与推理导读](ARCHITECTURE.md) | 中文 |
| 查看核心性能数据、运行本地 GPU 基准与微基准 | [性能与基准指南](PERFORMANCE.md) | 中文 |
| 从源码构建（Linux / MKL / macOS / CUDA）并运行测试 | [开发与构建指南](DEVELOPMENT.md) | EN |
| 维护 GitHub Pages 展示页与 Wasm 实验室 | [Pages 维护指南](../site/README.md) | EN |

## 4. 实验记录与历史归档

- **工程实验结论**
  - [FP16 / BF16 混合精度实验](experiments/mixed-precision.md) — 解释为何生产推理维持 F32。
  - [cuda-oxide 自定义 CUDA 算子实验](experiments/cuda-oxide.md) — 独立 Rust-to-PTX LeakyReLU 对照与取舍。
- **性能基准归档（`docs/benchmarks/`）**
  - CUDA Graph 专项：[2026-12-05 跨句复用（#77）](benchmarks/2026-12-05-cuda-graph-reuse.md)、[2026-11-20 提前捕获与位置更新（#51/#52）](benchmarks/2026-11-20-cuda-graph-capture.md)。
  - 发布版 Sun CUDA 对照：[1.3.4](benchmarks/v1.3.4-sun-cuda.md)、[1.3.3](benchmarks/v1.3.3-sun-cuda.md)、[1.3.2](benchmarks/v1.3.2-sun-cuda.md)、[1.3.1](benchmarks/v1.3.1-sun-cuda.md)、[1.3.0](benchmarks/v1.3.0-sun-cuda.md)、[1.2.2](benchmarks/v1.2.2-sun-cuda.md)。
  - 其他专项：[转置卷积](benchmarks/2026-11-16-cuda-transposed-convolution.md)、[文本前端](benchmarks/2026-11-15-text-frontend.md)、[2026-11-06 本地基线](benchmarks/2026-11-06-sun-cuda.md)、[通道归一化修复](benchmarks/v1.2.2-layer-norm-fix.md)、[2026 年 7 月历史测量](history/performance-2026-07.md)。
- **版本发布说明（`docs/releases/`）**
  - [v1.6.0](releases/v1.6.0.md) · [v1.5.1](releases/v1.5.1.md) · [v1.5.0](releases/v1.5.0.md) · [v1.4.0](releases/v1.4.0.md) · [v1.3.7](releases/v1.3.7.md) · [v1.3.6](releases/v1.3.6.md) · [v1.3.5](releases/v1.3.5.md) · [v1.3.4](releases/v1.3.4.md) · [v1.3.3](releases/v1.3.3.md) · [v1.3.2](releases/v1.3.2.md) · [v1.3.1](releases/v1.3.1.md) · [v1.3.0](releases/v1.3.0.md) · [v1.2.2](releases/v1.2.2.md) · [v1.2.1](releases/v1.2.1.md) · [v1.2.0](releases/v1.2.0.md) · [v1.1.0](releases/v1.1.0.md) · [v1.0.2](releases/v1.0.2.md) · [v1.0.1](releases/v1.0.1.md) · [v1.0.0](releases/v1.0.0.md)。

文档随代码同步演进；查阅旧版本时请切换到对应 [Git 标签](https://github.com/ricardomlee/gpt-sovits-rs/tags)。
