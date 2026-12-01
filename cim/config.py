"""CIM 配置：全部超参集中于此，configs/*.yaml 覆盖默认值。不散落魔法数。"""
from dataclasses import dataclass, field, fields, is_dataclass, asdict

import yaml


@dataclass
class VisionConfig:
    img_size: int = 64
    patch: int = 8
    depth: int = 4
    heads: int = 4
    mlp_ratio: int = 4


@dataclass
class AudioConfig:
    mel_bins: int = 64
    frames: int = 16
    channels: int = 32


@dataclass
class LanguageConfig:
    embed_dim: int = 256     # 语言向量维度（hash=256；bge-small-zh=512）
    num_roles: int = 2       # 来源数：0=world（外部输入） 1=self（自身输出）


@dataclass
class ProprioConfig:
    dim: int = 6


@dataclass
class EncoderConfig:
    token_dim: int = 256
    vision: VisionConfig = field(default_factory=VisionConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    lang: LanguageConfig = field(default_factory=LanguageConfig)
    proprio: ProprioConfig = field(default_factory=ProprioConfig)


@dataclass
class WorldModelConfig:
    h_dim: int = 128
    z_cat: int = 16          # 离散随机变量的个数
    z_dim: int = 16          # 每个变量的类别数
    hidden: int = 256
    action_dim: int = 8
    free_bits: float = 1.0   # 防后验坍缩
    kl_balance: float = 0.8
    cf_weight: float = 0.1   # 反事实损失权重


@dataclass
class WorkspaceConfig:
    capacity: int = 7        # M1 写死：米勒定律 7±2
    decay: float = 0.9       # M1 写死：意识流衰减 γ
    learnable_attn: bool = False  # False -> L3 零可训参数
    pred_err_gain: float = 0.0    # α=0：M1 关闭 L4->L3 反向增益


@dataclass
class SelfModelConfig:
    h_dim: int = 128
    intent_dim: int = 32


@dataclass
class LearningConfig:
    """'怎么学' 与 '学什么' 分离；M1 只实现默认档，其余留接口。"""
    world_model: str = "grad"
    encoder: str = "toy_trainable"
    projection: str = "grad"
    align: str = "contrastive"
    salience: str = "manual"
    self_model: str = "grad"
    policy: str = "interface_only"


@dataclass
class LossConfig:
    wm: float = 1.0
    align: float = 0.1
    sparse: float = 0.01
    self: float = 0.5
    meta: float = 0.1
    rl: float = 1.0
    causal: float = 2.0      # 因果分离（来源 gate）权重
    identity: float = 0.03   # 身份一致性正则权重（要小，防锁死 h_self）


@dataclass
class TrainConfig:
    """运行 / 实验配置（无离线训练阶段；供冒烟 / 探针 / 消融与策略使用）。"""
    batch: int = 8
    seq_len: int = 16
    lr: float = 3e-4
    amp: bool = True
    device: str = "cuda"
    seed: int = 0
    imagine_horizon: int = 8               # 策略前瞻步数（MCTS / grad_ac）
    gamma: float = 0.99


@dataclass
class CIMConfig:
    encoder: EncoderConfig = field(default_factory=EncoderConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    workspace: WorkspaceConfig = field(default_factory=WorkspaceConfig)
    self_model: SelfModelConfig = field(default_factory=SelfModelConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


def _build(cls, data):
    if not is_dataclass(cls) or not isinstance(data, dict):
        return data
    kwargs = {}
    for f in fields(cls):
        if f.name in data:
            val = data[f.name]
            if is_dataclass(f.type) and isinstance(val, dict):
                kwargs[f.name] = _build(f.type, val)
            else:
                kwargs[f.name] = val
    return cls(**kwargs)


def load_config(path=None) -> CIMConfig:
    """读取 YAML（可为空/缺省）覆盖 dataclass 默认值。"""
    data = {}
    if path is not None:
        with open(path, "r", encoding="utf-8") as fp:
            data = yaml.safe_load(fp) or {}
    return _build(CIMConfig, data)


def config_to_dict(cfg: CIMConfig) -> dict:
    return asdict(cfg)
