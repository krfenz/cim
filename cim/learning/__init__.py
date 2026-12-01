"""可插拔学习机制：'怎么学' 与 '学什么' 分离。"""
from .align import align_loss
from .cca import CCAProjection, cca_stat, whitening
from .es import EvolutionStrategy
from .policy import (
    ESPolicy,
    GradACPolicy,
    MCTSPolicy,
    PolicyBase,
    RandomPolicy,
    build_policy,
)
from .projection import build_projection
from .salience import ESSalience, LearnedSalience, ManualSalience, build_salience

__all__ = [
    "align_loss",
    "CCAProjection",
    "cca_stat",
    "whitening",
    "EvolutionStrategy",
    "build_policy",
    "PolicyBase",
    "RandomPolicy",
    "GradACPolicy",
    "ESPolicy",
    "MCTSPolicy",
    "build_projection",
    "build_salience",
    "ManualSalience",
    "LearnedSalience",
    "ESSalience",
]
