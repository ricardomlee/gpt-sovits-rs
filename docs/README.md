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
| 一键准备指定版本或转换 v2 至 v5 模型 | [模型与音色准备指南](MODELS.md) | 中文 |
| 查看公开音频样本来源与复现参数 | [公开样本说明](../examples/samples/README.md) | EN |
| 在桌面浏览器运行 WebAssembly 语音实验 | [Wasm 实验指南](../experiments/wasm-sovits/README.md#prepare-a-voice) | EN |

## 2. 部署与接口参考

| 你想做什么 | 推荐阅读 | 语言 |
| --- | --- | --- |
| 按硬件选型、正式部署 CPU / CUDA / 原生服务、管理多音色 | [生产部署指南](DEPLOYMENT.md)（默认端口 `9880`） | 中文 |
| 查阅 CLI 参数、Rust Library 与全部 HTTP 接口 | [API 参考](API.md) | EN |
| 给 Claude Code / Codex / Cursor / OpenClaw 安装语音 Skill | [通用 Agent Skill](../skills/gpt-sovits-tts/SKILL.md) | EN |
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
  - 在[基准报告目录](benchmarks/)按日期或发布标签查找 Sun CUDA 对照、转置卷积、文本前端和通道归一化报告。
- **发布说明**
  - [最新稳定版](https://github.com/ricardomlee/gpt-sovits-rs/releases/latest) · [全部发布记录](https://github.com/ricardomlee/gpt-sovits-rs/releases) · [仓库内的历史说明](releases/)

文档随代码同步演进；查阅旧版本时请切换到对应 [Git 标签](https://github.com/ricardomlee/gpt-sovits-rs/tags)。
