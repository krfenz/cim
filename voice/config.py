"""voice 配置：全部超参集中于此，``configs/voice.yaml`` 覆盖默认值。

与 ``cim/config.py`` 同风格：dataclass 默认值 + YAML 覆盖，不散落魔法数。
"""
from __future__ import annotations

import typing
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml

#: CIM 项目根（voice 的上一级）
ROOT = Path(__file__).resolve().parent.parent


@dataclass
class LLMConfig:
    enable: bool = True
    base_url: str = "https://api.deepseek.com/v1"
    api_key: str = ""
    model: str = "deepseek-chat"
    temperature: float = 0.8
    max_tokens: int = 256
    timeout: float = 60.0
    fallback_reply: str = "（网络有点问题，稍后再聊吧～）"
    # --- 本地 Qwen 服务（总控 GUI 可一键启停）---
    server_model: str = ""       # 空 -> models/qwen2.5-3b-instruct-q4_k_m.gguf
    n_ctx: int = 2048
    n_gpu_layers: int = 0        # 0=纯 CPU；-1=全部放 GPU（需 CUDA 版 llama-cpp-python）


@dataclass
class VoiceConfig:
    enable: bool = True
    voice: str = "zh-CN-XiaoxiaoNeural"
    rate: str = "+0%"
    volume: str = "+0%"
    pitch: str = "+0Hz"
    cache_dir: str = ""          # 空 -> ROOT/.cache/voice


@dataclass
class RVCConfig:
    enable: bool = False
    root: str = ""            # 空 -> 读环境变量 RVC_ROOT
    model: str = "deng.pth"
    f0_up: int = 0
    f0_method: str = "rmvpe"
    index_rate: float = 0.75
    index: str = ""


@dataclass
class ASRConfig:
    enable: bool = True
    backend: str = "faster_whisper"
    model: str = "small"
    device: str = "auto"
    compute_type: str = "auto"
    language: str = "zh"
    download_root: str = ""      # 空 -> ROOT/.cache/hf
    beam_size: int = 5


@dataclass
class EarsConfig:
    enable: bool = False
    device: str = ""             # 空 -> 系统默认；数字=索引；其它=名称片段
    sample_rate: int = 16000
    vad: str = "energy"          # energy | webrtc
    threshold: float = 0.01
    silence_ms: int = 700
    max_utterance_s: float = 15.0
    min_speech_ms: int = 250
    emit_audio: bool = True      # 是否把语音片段 -> mel 喂 CIM 的 audio 模态


@dataclass
class CameraConfig:
    enable: bool = False         # 打开后启动摄像头 -> vision 模态
    device: int = 0              # 摄像头索引
    fps: float = 5.0             # 采样帧率
    size: int = 64               # 送 CIM 的边长


@dataclass
class WebToolConfig:
    allow_domains: list = field(default_factory=lambda: [
        "bilibili.com", "baidu.com", "bing.com", "duckduckgo.com",
        "sogou.com", "so.com", "wikipedia.org", "github.com", "zhihu.com", "doubao.com"])
    max_kb: int = 512            # 单页正文上限（KB）
    search_backend: str = "sogou"   # sogou | 360 | bing | baidu | duckduckgo（失败自动回退）
    timeout: float = 20.0


@dataclass
class BilibiliToolConfig:
    enable: bool = True
    cookie: str = ""             # 需要字幕/高清时填（SESSDATA=...）


@dataclass
class ObsidianToolConfig:
    enable: bool = False
    vault: str = ""              # 库根目录（读取工作区外路径时，需写进 tools.c_drive_exceptions 白名单）
    write_dir: str = "BINK"      # 只允许在该子目录新建/追加


@dataclass
class DoubaoToolConfig:
    enable: bool = False
    profile_dir: str = ""        # 登录态目录（建议放在工作区内）


@dataclass
class ToolsConfig:
    enable: bool = False         # 总开关（默认关，先干跑）
    dry_run: bool = True         # 干跑：只记录不真正执行
    approval: str = "write,interact"    # 逗号分隔：需要人工确认的档位
    max_steps: int = 4           # 一轮对话内最多工具调用步数
    rate_limit_per_min: int = 30
    c_drive_exceptions: list = field(default_factory=list)   # 允许读写的工作区外路径（显式白名单）
    web: WebToolConfig = field(default_factory=WebToolConfig)
    bilibili: BilibiliToolConfig = field(default_factory=BilibiliToolConfig)
    obsidian: ObsidianToolConfig = field(default_factory=ObsidianToolConfig)
    doubao: DoubaoToolConfig = field(default_factory=DoubaoToolConfig)


@dataclass
class CIMConfig:
    enable: bool = True
    config: str = "configs/default.yaml"
    checkpoint: str = ""
    tick_hz: float = 10.0
    device: str = "cpu"
    # --- 语言模态：把 Qwen 对话文本接进 CIM（冻结编码器，不训练）---
    embed: str = "hash"                    # hash（零依赖，离线）| bge（本地 bge-small-zh）
    embed_model: str = "BAAI/bge-small-zh-v1.5"
    # --- 在线迭代学习（不训练；边用边小步更新）---
    online_lr: float = 1e-4
    gate_lr: float = 3e-3                  # 因果分离门单独步长（信号弱，需更快）
    update_every: int = 8                  # 每 N 步做一次在线更新（learn_on_turn=false 时用）
    learn_on_turn: bool = True             # 对话驱动：每次观测（每轮对话）都学一步
    learn_min_pred_err: float = 0.0        # 仅当 pred_err 超过该值才学（0=每轮都学）
    save_every: int = 200                  # 每 N 步落一次盘
    # 在线更新范围（逗号分隔）：lang=语言投影 / world=世界模型 / self=自模型
    # 另有各感官编码器投影：vision / audio / proprio
    online_scope: str = "lang,world,self"
    # 稳定性保护：更新后损失变差则回滚
    online_guard: bool = True
    online_guard_tol: float = 0.05         # 允许的相对恶化容忍（5%）
    # --- 闭环 / 内在动机（重点：让 CIM 真正动起来）---
    policy: str = "mcts"                   # 行为策略：interface_only | es | mcts
    pred_err_gain: float = 0.1             # α：L4 预测误差反向调制 L3（>0 开启“意外敏感”）
    salience: str = ""                     # 显著性档覆盖："" 用配置默认；learned 时吃 intent
    # --- 自我指涉问答（读取内部快照，强约束转述）---
    self_report: bool = True               # 关键词命中时注入内部状态快照
    self_report_always: bool = False       # 调试：每轮都注入快照
    # --- 输出通路 ---
    output_mode: str = "qwen_chat"         # qwen_chat（Qwen 直接答）| qwen_render（CIM 定内容，Qwen 只渲染）


@dataclass
class MemoryConfig:
    enable: bool = True
    path: str = ""                         # 空 -> .cache/voice/memory.jsonl
    top_k: int = 3
    write: bool = True
    max_records: int = 2000


@dataclass
class RenderConfig:
    strict: bool = True                    # 强约束：只转述脚手架、禁止新增
    use_commonsense: bool = True           # 检索为空时向常识库(Qwen)取一句事实
    grammar: str = ""                      # 可选 GBNF（留空不用）


@dataclass
class ShellConfig:
    llm: LLMConfig = field(default_factory=LLMConfig)
    voice: VoiceConfig = field(default_factory=VoiceConfig)
    rvc: RVCConfig = field(default_factory=RVCConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    ears: EarsConfig = field(default_factory=EarsConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    tools: ToolsConfig = field(default_factory=ToolsConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    render: RenderConfig = field(default_factory=RenderConfig)
    cim: CIMConfig = field(default_factory=CIMConfig)


def _build(cls, data):
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    hints = typing.get_type_hints(cls)
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            val = data[f.name]
            t = hints.get(f.name, f.type)
            if is_dataclass(t) and isinstance(val, dict):
                kwargs[f.name] = _build(t, val)
            else:
                kwargs[f.name] = val
    return cls(**kwargs)


def load_config(path: str | Path | None = None) -> ShellConfig:
    data: dict = {}
    if path is not None:
        p = Path(path)
        if not p.is_absolute():
            p = ROOT / p
        if p.exists():
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    return _build(ShellConfig, data)


def config_to_dict(cfg: ShellConfig) -> dict:
    return asdict(cfg)


def save_config(cfg: ShellConfig, path: str | Path) -> Path:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(config_to_dict(cfg), allow_unicode=True, sort_keys=False),
                 encoding="utf-8")
    return p


def cache_dir(cfg: ShellConfig) -> Path:
    d = Path(cfg.voice.cache_dir) if cfg.voice.cache_dir else (ROOT / ".cache" / "voice")
    d.mkdir(parents=True, exist_ok=True)
    return d
