# 第三方组件与许可证

本仓库**不包含**任何第三方源代码副本。以下依赖以包的形式由用户自行安装。

| 组件 | 用途 | 许可证 |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch) | 张量计算与自动微分 | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) | 数值运算 | BSD-3-Clause |
| [einops](https://github.com/arogozhnikov/einops) | 张量重排 | MIT |
| [PyYAML](https://github.com/yaml/pyyaml) | 配置解析 | MIT |
| [matplotlib](https://github.com/matplotlib/matplotlib) | 结果绘图 | PSF-based (Matplotlib License) |
| [pytest](https://github.com/pytest-dev/pytest) | 测试 | MIT |
| [Qwen2.5](https://github.com/QwenLM/Qwen2.5)（模型权重） | 本地语言基座 | Apache-2.0 |
| [llama.cpp](https://github.com/ggerganov/llama.cpp) / [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) | GGUF 推理 | MIT |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) | 语音识别 | MIT |
| [edge-tts](https://github.com/rany2/edge-tts) | 语音合成 | GPL-3.0 |
| [PyQt5](https://riverbankcomputing.com/software/pyqt/) | 可视化总控 | GPL v3 / 商业双许可 |
| [RVC](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) | 变声（外部工具，不随仓库分发） | MIT |
| [bge-small-zh-v1.5](https://github.com/FlagOpen/FlagEmbedding)（模型权重） | 文本编码 | MIT |

## 说明

- `edge-tts` 与 `PyQt5` 采用 GPL 系许可证。它们只被 `voice/` 语音壳与 GUI 使用，
  **心智核心 `cim/` 与 `scripts/` 的测试完全不依赖它们**，可以单独使用。
- 模型权重（Qwen GGUF、bge）不随仓库分发，下载后请遵守各自许可证。
- `docs/assets/` 中的图片由本仓库的 `_make_figures.py` 脚本生成，随仓库以 MIT 发布。
- `runs/*.json` 与 `docs/assets/mind_learn_trace.jsonl` 是本项目实测产物，随仓库以 MIT 发布。

如果你认为本仓库遗漏了某个来源声明，请开 issue，会尽快补上。