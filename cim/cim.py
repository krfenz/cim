"""CIM 顶层：串联 L1-L4 + 单步/rollout/损失计算。

数据流：obs -> L2 tokens -> o_embed -> L1 (h,z) -> L3 broadcast -> L4 pred_err -> 回注 L3。
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import losses
from .config import CIMConfig
from .encoders.unified import MultiSensoryEncoder
from .learning.align import align_loss
from .learning.policy import build_policy
from .learning.salience import build_salience
from .self_model.self_model import CausalGate, SelfModel
from .workspace.gws import GlobalWorkspace
from .world_model.rssm import RSSM, categorical_kl

_MODALITIES = ("vision", "audio", "proprio", "lang")


@dataclass
class CIMState:
    h: torch.Tensor          # L1 确定性隐状态
    z: torch.Tensor          # L1 离散随机状态
    slots: torch.Tensor      # L3 工作空间槽位（意识流）
    h_self: torch.Tensor     # L4 自模型隐状态
    intent: torch.Tensor     # L4 意图向量
    pred_err: torch.Tensor   # 上一步预测误差（标量）


class CIM(nn.Module):
    def __init__(self, cfg: CIMConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.encoder.token_dim
        self.encoder = MultiSensoryEncoder(cfg.encoder, cfg.learning.projection)
        self.world_model = RSSM(cfg.world_model, embed_dim=d)
        self.workspace = GlobalWorkspace(cfg.workspace, dim=d)
        self.self_model = SelfModel(cfg.self_model, dim=d)
        self.gate = CausalGate(cfg.world_model.h_dim, cfg.world_model.action_dim, d)
        self.salience = build_salience(cfg)
        self.policy = build_policy(cfg, world_model=self.world_model)

    def init_state(self, batch, device):
        h, z = self.world_model.init_state(batch, device)
        slots = self.workspace.init_slots(batch, device)
        h_self = self.self_model.init_state(batch, device)
        intent = torch.zeros(batch, self.cfg.self_model.intent_dim, device=device)
        pred_err = torch.zeros((), device=device)
        return CIMState(h, z, slots, h_self, intent, pred_err)

    def step(self, obs, action, state: CIMState):
        tokens, mask = self.encoder(obs, batch=state.h.shape[0])   # L2
        o_embed = tokens.mean(dim=1)
        h, z, prior_logits, post_logits = self.world_model.observe(
            o_embed, action, state.h, state.z
        )                                                    # L1

        candidates = torch.cat([tokens, state.slots], dim=1)
        salience = self.salience(candidates, state.intent, state.pred_err)
        broadcast, slots, attn = self.workspace(tokens, state.slots, salience)  # L3

        h_pred, intent, uncertainty, h_self = self.self_model(broadcast, state.h_self)  # L4
        pred_err_vec = (h_pred - h.detach()).pow(2).mean(dim=-1)  # 每样本预测误差
        pred_err = pred_err_vec.mean()                            # 标量，供 L3 增益使用

        # 因果分离门：本步变化由 self 引起的比例；身份一致性：h_self 跨步稳定
        gate = self.gate(state.h, h, h_self, action, o_embed)
        identity = 1.0 - F.cosine_similarity(h_self, state.h_self, dim=-1, eps=1e-6).mean()

        new_state = CIMState(h, z, slots, h_self, intent, pred_err)
        out = {
            "tokens": tokens, "mask": mask, "o_embed": o_embed,
            "h": h, "z": z, "prior_logits": prior_logits, "post_logits": post_logits,
            "broadcast": broadcast, "slots": slots, "salience": salience, "attn": attn,
            "h_pred": h_pred, "intent": intent, "uncertainty": uncertainty,
            "pred_err": pred_err, "pred_err_vec": pred_err_vec,
            "gate": gate, "identity": identity,
        }
        return out, new_state

    def compute_losses(self, obs_seq, action_seq, reward, cont):
        """沿时间展开并累加各损失。"""
        b, t = action_seq.shape[0], action_seq.shape[1]
        state = self.init_state(b, action_seq.device)
        acc = {k: 0.0 for k in ("wm", "align", "sparse", "self", "meta", "cf")}

        for i in range(t):
            obs = {m: (obs_seq[m][:, i] if obs_seq.get(m) is not None else None) for m in _MODALITIES}
            out, state = self.step(obs, action_seq[:, i], state)

            acc["wm"] = acc["wm"] + losses.recon_loss(self.world_model.decode(out["h"], out["z"]), out["o_embed"])
            acc["wm"] = acc["wm"] + losses.reward_loss(self.world_model.predict_reward(out["h"], out["z"]), reward[:, i])
            acc["wm"] = acc["wm"] + losses.continue_loss(self.world_model.predict_continue(out["h"], out["z"]), cont[:, i])
            acc["wm"] = acc["wm"] + categorical_kl(
                out["post_logits"], out["prior_logits"],
                self.cfg.world_model.z_cat, self.cfg.world_model.z_dim, self.cfg.world_model.free_bits,
            ).mean()

            if i + 1 < t:
                cf = self.world_model.counterfactual_obs(out["h"], out["z"], action_seq[:, i])
                nxt = {m: (obs_seq[m][:, i + 1] if obs_seq.get(m) is not None else None) for m in _MODALITIES}
                nxt_tokens, _ = self.encoder(nxt)
                acc["cf"] = acc["cf"] + F.mse_loss(cf, nxt_tokens.mean(dim=1).detach())

            acc["align"] = acc["align"] + align_loss(out["tokens"], out["mask"], self.cfg.learning.align)
            acc["sparse"] = acc["sparse"] + losses.sparse_loss(out["salience"])
            acc["self"] = acc["self"] + losses.self_loss(out["h_pred"], out["h"])
            acc["meta"] = acc["meta"] + losses.meta_loss(out["uncertainty"], out["pred_err_vec"])

        parts = {
            "wm": (acc["wm"] + self.cfg.world_model.cf_weight * acc["cf"]) / t,
            "align": acc["align"] / t,
            "sparse": acc["sparse"] / t,
            "self": acc["self"] / t,
            "meta": acc["meta"] / t,
        }
        return parts

    @torch.no_grad()
    def fit_nograd(self, obs_seq):
        """拟合无梯度组件（CCA 投影，M2）。返回拟合的投影数。"""
        if obs_seq is None:
            return 0
        any_mod = next(iter(obs_seq.values()))
        t = any_mod.shape[1]
        n = 0
        for i in range(t):
            obs = {m: (obs_seq[m][:, i] if obs_seq.get(m) is not None else None) for m in _MODALITIES}
            n += self.encoder.fit(obs)
        return n

    @torch.no_grad()
    def rollout(self, obs_seq, action_seq):
        """无梯度 rollout，返回逐步输出列表（探针 / 想象力用）。"""
        b, t = action_seq.shape[0], action_seq.shape[1]
        state = self.init_state(b, action_seq.device)
        outs = []
        for i in range(t):
            obs = {m: (obs_seq[m][:, i] if obs_seq.get(m) is not None else None) for m in _MODALITIES}
            out, state = self.step(obs, action_seq[:, i], state)
            outs.append(out)
        return outs, state
