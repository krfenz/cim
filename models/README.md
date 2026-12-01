# models/

这个目录**不随仓库分发**任何权重（体积原因），`.gitignore` 已忽略 `models/*.gguf` 等。

## 需要什么

### 1. 语言基座（可选）

CIM 本身用不到它 —— `lang` 模态用的是 `bge-small-zh`（由 `voice/mind/embedder.py` 自动下载/缓存）。
只有你想跑**语音对话**（`voice/llm_server.py`）时才需要一个 chat 模型：

- 推荐：**Qwen2.5-3B-Instruct Q4_K_M**（约 1.96GB）
- 下载后放到本目录，文件名任意，在 `configs/voice.yaml` 的 `llm.server_model` 里指向它。

不同量化档位对显存/内存要求差别很大，3B Q4_K_M 纯 CPU 也能跑（默认实现就是 CPU）。

### 2. bge 文本编码器（可选，自动获取）

`cim.embed: bge` 时使用 `bge-small-zh-v1.5`（512 维）。
若网络不可用，把 `configs/voice.yaml` 的 `cim.embed` 改成 `hash`，用无语义哈希兜底（功能可用，语义变弱）。

### 3. RVC 变声（可选，外部工具）

不随仓库分发，也不在 `requirements` 里。装好后用环境变量指向它：

```bash
export RVC_ROOT=/path/to/RVC          # Windows: set RVC_ROOT=D:\path\to\RVC
# 或在配置里写 rvc.root: /path/to/RVC
```

未设置时，语音壳仍可运行，只是跳过变声环节。