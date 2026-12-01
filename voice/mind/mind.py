"""心智核心桥：把对话文本接进 CIM，并让 CIM **在线迭代学习**（不训练）。

- 语言模态：``TextEmbedder``（冻结编码器）把用户/助手文本变成向量 -> CIM 观测。
- 在线学习：每 ``update_every`` 步用**自监督损失**（世界模型重构 + KL + 自预测 + 元认知）
  小步更新轻量部分（语言投影 / 世界模型 / 自模型，范围见 ``online_scope``），无离线训练阶段。
- 稳定性：``online_guard`` 打开时，若更新后损失变差则回滚该步。
- 可观测：每次 tick 记 ``pred_err`` / ``loss`` 进 ``hist``，``trend()`` 给出首尾窗口对照。
- 持久化：每 ``save_every`` 步把权重落 ``.cache/voice/cim_online.pt``，下次续学。
"""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path

from ..config import ROOT, CIMConfig


def _detach_state(state):
    from cim.cim import CIMState

    return CIMState(*(t.detach() for t in (
        state.h, state.z, state.slots, state.h_self, state.intent, state.pred_err)))


#: 来源 role -> id（0=world 外部输入；1=self 自身输出）
ROLE_IDS = {"world": 0, "self": 1}


def _lvl(v: float, hi: float, mid: float) -> str:
    return "高" if v >= hi else ("中" if v >= mid else "低")


def format_state(snap: dict) -> str:
    """把一份内部快照（纯标量）转成结构化中文描述（零训练、可解释）。"""
    if not snap:
        return ""
    role = {"self": "自身输出", "world": "外部输入", "idle": "空闲心跳"}.get(
        snap.get("role"), str(snap.get("role")))
    focus = "延续" if snap["focus_cos"] >= 0.8 else "切换"
    selfs = "稳定" if snap["self_stability"] >= 0.8 else "漂移"
    src = "自身推断/输出(self)" if snap["source_gate"] >= 0.5 else "外部输入(world)"
    pe, unc = snap["pred_err"], snap["uncertainty"]
    return (
        "【CIM内部快照】\n"
        f"- 最近观测来源: {role}\n"
        f"- 注意力焦点(GWT): {focus}（与上一步余弦 {snap['focus_cos']:.2f}）\n"
        f"- 自我状态 h_self: {selfs}（时序余弦 {snap['self_stability']:.2f}）\n"
        f"- 预测误差 pred_err: {_lvl(pe, 0.02, 0.01)}（{pe:.4f}）\n"
        f"- 不确定性 uncertainty: {_lvl(unc, 0.6, 0.45)}（{unc:.2f}）\n"
        f"- 来源归因(gate): 本步变化主要来自 {src}（gate={snap['source_gate']:.2f}）"
    )


class Mind:
    def __init__(self, cfg: CIMConfig):
        self.cfg = cfg
        self.enabled = bool(cfg.enable)
        self.pred_err = 0.0
        self.uncertainty = 0.0
        self.intent_norm = 0.0
        self.tick = 0
        self.updates = 0
        self.rollbacks = 0
        self.learns = 0                  # 对话驱动的学习步数
        self.last_learn: dict = {}       # 最近一次学习的效果（recon/loss 前后）
        self.loss = 0.0
        self.recon = 0.0
        self.reward_loss = 0.0
        self.self_stability = 1.0        # h_self 相邻 tick 余弦（身份一致性）
        self.source_gate = 0.5           # 因果分离门（self 归因比例）
        self.hist: deque = deque(maxlen=2000)   # 每次 tick 记 pred_err / loss，供趋势观测
        self.snapshots: deque = deque(maxlen=200)   # 内部心智快照（observe 轮 + 最近心跳）
        self.error = ""
        self.loaded = False
        self.embed_mode = cfg.embed
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stop.set()
        self._thread: threading.Thread | None = None
        self._model = None
        self._state = None
        self._device = cfg.device
        self._embedder = None
        self._opt = None
        self._gate_opt = None
        self._action = None          # 上一步策略产出的动作（Dreamer 式：喂给下一步）
        self._prev_cf = None         # 上一步 (h,z,action)，供下一步算反事实
        # 多模态输入缓冲（10Hz tick 时组装）：lang 持续，audio/vision 取用即清
        self._buf: dict = {"lang": None, "audio": None, "vision": None, "proprio": None,
                           "lang_src": None}
        self._role_id = 0                # 最近一次观测的来源（0=world 1=self）
        self._prev_h_self = None         # 上一步 h_self（算身份一致性）
        self._mel_bins = 64
        self._frames = 16
        self._img_size = 64
        if cfg.checkpoint:
            ck = Path(cfg.checkpoint)
            self._ckpt = ck if ck.is_absolute() else (ROOT / ck)
        else:
            self._ckpt = ROOT / ".cache" / "voice" / "cim_online.pt"

    # ------------------------------------------------------------------ 生命周期
    def start(self) -> None:
        if not self.enabled or not self._stop.is_set():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="MindTick")
        self._thread.start()

    def stop(self) -> None:
        if self._stop.is_set():
            return
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self._save()

    def load(self) -> None:
        """同步加载（不启动心跳）；供离线脚本 / 观测台使用。"""
        if not self.loaded:
            self._load()

    def save(self) -> None:
        """立即落盘（供离线脚本使用）。"""
        self._save()

    @property
    def running(self) -> bool:
        return not self._stop.is_set()

    def reload(self) -> None:
        """重新从磁盘加载权重（保持心跳线程状态）。"""
        if not self.enabled:
            return
        was_running = self.running
        if was_running:
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None
        with self._lock:
            self._model = None
            self.loaded = False
            self.error = ""
            self._load()
        if was_running:
            self.start()

    # ------------------------------------------------------------------ 对外
    def observe(self, text: str, role: str = "world") -> None:
        """把一段对话文本喂给 CIM 的 ``lang`` 模态（并可能触发一次在线更新）。

        ``role``：``world``=外部输入（用户/环境），``self``=自身输出（助手回复）。
        来源会作为独立嵌入进 CIM，供因果分离头学习“谁引起的”。
        """
        if not self.enabled or not self.loaded or not text:
            return
        import torch

        with self._lock:
            self._buf["lang"] = torch.from_numpy(
                self._embedder.encode(text)).unsqueeze(0).to(self._device)
            self._role_id = ROLE_IDS.get(role, 0)
            self._buf["lang_src"] = torch.tensor(
                [[self._role_id]], dtype=torch.long, device=self._device)
            self._tick_once(allow_update=True)

    def observe_audio(self, audio, sr: int = 16000) -> None:
        """把一段原始音频 -> 对数梅尔谱喂给 CIM 的 ``audio`` 模态（不立即 tick，等 10Hz 心跳）。"""
        if not self.enabled or not self.loaded:
            return
        import torch

        from .senses import log_mel

        with self._lock:
            mel = log_mel(audio, sr=sr, n_mels=self._mel_bins, frames=self._frames)
            self._buf["audio"] = torch.from_numpy(mel).unsqueeze(0).to(self._device)

    def observe_vision(self, frame) -> None:
        """把一帧图像 -> 64² 张量喂给 CIM 的 ``vision`` 模态（不立即 tick）。"""
        if not self.enabled or not self.loaded:
            return
        import torch

        from .senses import frame_to_tensor

        with self._lock:
            t = frame_to_tensor(frame, size=self._img_size)
            self._buf["vision"] = torch.from_numpy(t).to(self._device)

    def _build_obs(self) -> dict:
        """组装本 tick 的多模态观测：lang(+来源) 持续；audio/vision 取用即清（对齐 10Hz）。"""
        obs = {m: self._buf.get(m) for m in ("lang", "audio", "vision", "proprio", "lang_src")}
        obs = {m: t for m, t in obs.items() if t is not None}
        for m in ("audio", "vision", "proprio"):
            self._buf[m] = None
        return obs

    # ------------------------------------------------------------------ 内部
    def _load(self) -> None:
        import torch

        from cim.cim import CIM
        from cim.config import load_config

        from .embedder import TextEmbedder

        if self._embedder is None:
            self._embedder = TextEmbedder(mode=self.cfg.embed, model_name=self.cfg.embed_model)
        path = Path(self.cfg.config)
        if not path.is_absolute():
            path = ROOT / path
        model_cfg = load_config(str(path) if path.exists() else None)
        model_cfg.encoder.lang.embed_dim = self._embedder.dim   # 与编码器维度对齐
        model_cfg.learning.policy = self.cfg.policy             # 行为策略（闭环）
        model_cfg.workspace.pred_err_gain = float(self.cfg.pred_err_gain)  # α>0：意外敏感
        if self.cfg.salience:                                   # 可选：显著性档（learned 吃 intent）
            model_cfg.learning.salience = self.cfg.salience
        device = self.cfg.device if (self.cfg.device == "cpu" or torch.cuda.is_available()) else "cpu"
        self._device = device
        self._model = CIM(model_cfg).to(device).train()
        self._state = self._model.init_state(1, device)
        self._action = torch.zeros(1, model_cfg.world_model.action_dim, device=device)
        self._mel_bins = int(model_cfg.encoder.audio.mel_bins)
        self._frames = int(model_cfg.encoder.audio.frames)
        self._img_size = int(model_cfg.encoder.vision.img_size)
        self._opt = torch.optim.Adam(self._online_params(), lr=float(self.cfg.online_lr))
        gparams = self._gate_params()
        self._gate_opt = (torch.optim.Adam(gparams, lr=float(self.cfg.gate_lr))
                          if gparams else None)
        if self._ckpt.exists():
            try:
                sd = torch.load(str(self._ckpt), map_location=device)
                self._model.load_state_dict(sd.get("model", sd), strict=False)
                self.tick = int(sd.get("tick", 0))
                self.updates = int(sd.get("updates", 0))
                self.rollbacks = int(sd.get("rollbacks", 0))
            except Exception:  # noqa: BLE001
                pass
        self.loaded = True

    def _scope(self) -> set:
        return {s.strip() for s in str(self.cfg.online_scope).split(",") if s.strip()}

    def _online_params(self):
        """在线更新的主干参数（工作空间零参数；因果门单独用 ``_gate_params``）。

        scope 取值：``lang`` / ``world`` / ``self`` / ``vision`` / ``audio`` / ``proprio`` / ``salience``。
        """
        scope = self._scope()
        enc = self._model.encoder
        params = []
        if "lang" in scope:
            params += list(enc.lang.parameters())
            params += list(enc.source_emb.parameters())        # 来源嵌入随语言一起训
        for m in ("vision", "audio", "proprio"):
            if m in scope:
                params += list(getattr(enc, m).parameters())
        if "world" in scope:
            params += list(self._model.world_model.parameters())
        if "self" in scope:
            params += list(self._model.self_model.parameters())
        if "salience" in scope:
            params += list(self._model.salience.parameters())
        return params

    def _gate_params(self):
        return list(self._model.gate.parameters()) if "self" in self._scope() else []

    @property
    def model(self):
        """暴露底层 CIM（供探针 / 诊断用；只读，勿在外部改结构）。"""
        return self._model

    def _tick_once(self, allow_update: bool) -> None:
        import torch
        import torch.nn.functional as F

        obs = self._build_obs()                          # 多模态：有则给、无则 mask
        action = self._action
        # 对话驱动：learn_on_turn 时每次观测都学一步；否则按 update_every 周期学
        if allow_update and self.cfg.learn_on_turn:
            due = True
        else:
            due = allow_update and (self.tick + 1) % max(1, int(self.cfg.update_every)) == 0
        prev_state = self._state
        prev_cf = self._prev_cf
        # 只有本步确实要更新时才保留计算图；心跳用 no_grad 省显存/算力
        if due:
            out, new_state = self._model.step(obs, action, prev_state)
        else:
            with torch.no_grad():
                out, new_state = self._model.step(obs, action, prev_state)
        self.pred_err = float(out["pred_err"].detach())
        self.uncertainty = float(out["uncertainty"].mean().detach())
        self.intent_norm = float(out["intent"].norm(dim=-1).mean().detach())
        self.source_gate = float(out["gate"].mean().detach())
        # 身份一致性：h_self 与上一步的余弦
        h_self = new_state.h_self.detach()
        if self._prev_h_self is not None and float(self._prev_h_self.norm()) > 1e-6 \
                and float(h_self.norm()) > 1e-6:
            cos = F.cosine_similarity(h_self, self._prev_h_self, dim=-1)
            self.self_stability = float(cos.mean())
        else:
            self.self_stability = 1.0
        self._prev_h_self = h_self.clone()
        self.tick += 1
        self._state = _detach_state(new_state)          # 截断 BPTT，防图增长
        # 闭环：observe 时用本步 broadcast 产出“下一步动作”（心跳复用，省算力）；
        # 每步都留下 (h,z,a) 供下一步反事实
        if allow_update:
            with torch.no_grad():
                self._action = self._model.policy.act(
                    out["broadcast"], out["h"], out["z"]).detach()
        self._prev_cf = (out["h"].detach(), out["z"].detach(), action.detach())
        # 惊喜阈值：pred_err 不够大就跳过本轮学习（learn_min_pred_err=0 表示每轮都学）
        if due and float(self.cfg.learn_min_pred_err) > 0 \
                and self.pred_err < float(self.cfg.learn_min_pred_err):
            due = False
        if due:
            self._online_update(out, obs, action, prev_state, prev_cf)
        self._snapshot(role=("observe" if allow_update else "idle"), out=out, state=new_state)
        self.hist.append({"tick": self.tick, "updates": self.updates,
                          "pred_err": round(self.pred_err, 6),
                          "recon": round(self.recon, 6),
                          "reward": round(self.reward_loss, 6), "loss": round(self.loss, 6)})
        if self.tick % max(1, int(self.cfg.save_every)) == 0:
            self._save()

    def _snapshot(self, role: str, out, state) -> None:
        """存一份内部心智快照（observe 轮 + 单个最近心跳；detach 到 CPU，不保图）。"""
        import torch.nn.functional as F

        if role == "idle" and self.snapshots and self.snapshots[-1]["role"] == "idle":
            return
        slots = state.slots.detach().float().cpu()
        if self.snapshots:
            prev = self.snapshots[-1]["slots"]
            fc = float(F.cosine_similarity(slots.reshape(-1), prev.reshape(-1), dim=0))
        else:
            fc = 1.0
        self.snapshots.append({
            "tick": self.tick,
            "role": ("self" if self._role_id == 1 else "world") if role == "observe" else "idle",
            "h_self": state.h_self.detach().float().cpu(),
            "h_env": state.h.detach().float().cpu(),
            "slots": slots,
            "o_embed": out["o_embed"].detach().float().cpu(),
            "pred_err": self.pred_err,
            "uncertainty": self.uncertainty,
            "self_stability": self.self_stability,
            "source_gate": self.source_gate,
            "focus_cos": fc,
        })

    def content_vector(self):
        """CIM 当前「内容向量」（最近一步的观测嵌入，numpy）；供检索式口用。"""
        with self._lock:
            if not self.snapshots:
                return None
            v = self.snapshots[-1].get("o_embed")
        return None if v is None else v.numpy()

    def encode(self, text: str):
        """把文本编码成 bge 向量（供记忆库写入/检索）。"""
        if self._embedder is None:
            return None
        return self._embedder.encode(text)

    def describe_state(self) -> str:
        """取最近一份「非空闲」快照，转成结构化中文（供自我指涉问答）。"""
        with self._lock:
            snap = None
            for s in reversed(self.snapshots):
                if s["role"] != "idle":
                    snap = s
                    break
            if snap is None and self.snapshots:
                snap = self.snapshots[-1]
            return format_state(snap)

    def _online_loss(self, out, cf=None):
        """自监督 + 内在动机损失（对齐思路.md §L1/L4）。

        = 重构 + KL + 奖励(内在 -pred_err) + 继续 + 自预测 + 元认知 + 稀疏 (+ 反事实)。
        返回 (总损失, 分项)；``recon`` 是最能反映"在学"的信号（KL 有 free-bits 下限）。
        """
        import torch
        import torch.nn.functional as F

        from cim.losses import (continue_loss, meta_loss, recon_loss, reward_loss,
                                self_loss, sparse_loss)
        from cim.world_model.rssm import categorical_kl

        mc = self._model.cfg
        recon = recon_loss(self._model.world_model.decode(out["h"], out["z"]), out["o_embed"])
        kl = categorical_kl(out["post_logits"], out["prior_logits"], mc.world_model.z_cat,
                            mc.world_model.z_dim, mc.world_model.free_bits).mean()
        # 内在奖励：降低“意外”（-pred_err）作为行为动机
        reward = reward_loss(self._model.world_model.predict_reward(out["h"], out["z"]),
                             -out["pred_err_vec"].detach())
        cont = continue_loss(self._model.world_model.predict_continue(out["h"], out["z"]),
                             torch.ones_like(out["pred_err_vec"]))
        self_pred = self_loss(out["h_pred"], out["h"])
        meta = meta_loss(out["uncertainty"], out["pred_err_vec"])
        sparse = sparse_loss(out["salience"])
        # 因果分离：gate 预测“本步变化由 self 引起”，用来源 role 标签监督（带 0.05 标签平滑）
        gate = out["gate"]
        target = self._role_id * (1.0 - 2 * 0.05) + 0.05
        causal = F.binary_cross_entropy(gate, torch.full_like(gate, float(target)))
        identity = out["identity"]                                # 身份一致性（越小越稳）
        total = (recon + kl + reward + cont
                 + float(mc.loss.self) * self_pred + float(mc.loss.meta) * meta
                 + float(mc.loss.sparse) * sparse
                 + float(mc.loss.causal) * causal + float(mc.loss.identity) * identity)
        parts = {"recon": recon, "kl": kl, "reward": reward, "cont": cont,
                 "self": self_pred, "meta": meta, "sparse": sparse,
                 "causal": causal, "identity": identity}
        # 模态对齐：仅在 vision+audio 都真实存在时才有意义（align_loss 取前两模态）
        mask = out["mask"]
        if mask.shape[1] >= 2 and bool((mask[:, 0] > 0).all()) and bool((mask[:, 1] > 0).all()):
            from cim.learning.align import align_loss

            align = align_loss(out["tokens"], mask, mc.learning.align)
            total = total + float(mc.loss.align) * align
            parts["align"] = align
        if cf is not None:
            total = total + float(mc.world_model.cf_weight) * cf
            parts["cf"] = cf
        return total, parts

    def _online_update(self, out, obs, action, prev_state, prev_cf) -> None:
        """小步在线更新；``online_guard`` 打开时若更新后损失变差则回滚。"""
        import torch
        import torch.nn.functional as F

        cf = None
        if prev_cf is not None:
            ph, pz, pa = prev_cf
            pred = self._model.world_model.counterfactual_obs(ph, pz, pa)
            cf = F.mse_loss(pred, out["o_embed"].detach())
        loss, parts = self._online_loss(out, cf=cf)
        params = self._online_params()
        gparams = self._gate_params()
        allp = params + gparams
        opts = [o for o in (self._opt, self._gate_opt) if o is not None]
        for o in opts:
            o.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)     # 主干与门分开裁剪，避免门被淹没
        if gparams:
            torch.nn.utils.clip_grad_norm_(gparams, 1.0)
        loss0 = float(loss.detach())
        recon_prev = self.recon
        recon_now = float(parts["recon"].detach())
        self.recon = recon_now
        self.reward_loss = float(parts["reward"].detach())
        self.last_learn = {"recon_before": round(recon_prev, 5),
                           "recon_after": round(recon_now, 5),
                           "loss0": round(loss0, 4)}

        if self.cfg.online_guard:
            backup = [p.detach().clone() for p in allp]
            for o in opts:
                o.step()
            loss1 = self._eval_loss(obs, action, prev_state)
            if loss1 > loss0 * (1.0 + float(self.cfg.online_guard_tol)):
                with torch.no_grad():                    # 变差 -> 回滚，不计入 updates
                    for p, b in zip(allp, backup):
                        p.copy_(b)
                self.rollbacks += 1
                self.loss = loss0
                self.last_learn.update({"applied": False, "reason": "rollback"})
                return
            self.loss = loss1
            self.last_learn["loss1"] = round(loss1, 4)
        else:
            for o in opts:
                o.step()
            self.loss = loss0
        self.updates += 1
        self.learns += 1
        self.last_learn["applied"] = True

    def _eval_loss(self, obs, action, prev_state) -> float:
        """在 step 前的状态上重算一次损失（用于回滚判据；不含反事实项）。"""
        import torch

        state = _detach_state(prev_state)
        with torch.no_grad():
            out, _ = self._model.step(obs, action, state)
            total, _ = self._online_loss(out)
            return float(total.detach())

    def trend(self) -> dict:
        """在线学习趋势：首/尾窗口的 pred_err / recon / loss 均值（只看已更新的步）。"""
        h = [x for x in self.hist if x["loss"] > 0]
        if len(h) < 4:
            return {}
        n = max(1, len(h) // 5)
        first, last = h[:n], h[-n:]

        def avg(recs, key):
            return sum(x[key] for x in recs) / len(recs)

        pe0, pe1 = avg(first, "pred_err"), avg(last, "pred_err")
        rc0, rc1 = avg(first, "recon"), avg(last, "recon")
        rw0, rw1 = avg(first, "reward"), avg(last, "reward")
        ls0, ls1 = avg(first, "loss"), avg(last, "loss")
        return {"pred_err_first": round(pe0, 4), "pred_err_last": round(pe1, 4),
                "recon_first": round(rc0, 4), "recon_last": round(rc1, 4),
                "reward_first": round(rw0, 4), "reward_last": round(rw1, 4),
                "loss_first": round(ls0, 4), "loss_last": round(ls1, 4),
                "pred_err_down": pe1 < pe0, "recon_down": rc1 < rc0,
                "reward_down": rw1 < rw0, "loss_down": ls1 < ls0}

    def _save(self) -> None:
        if self._model is None:
            return
        import torch

        try:
            self._ckpt.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": self._model.state_dict(), "tick": self.tick,
                        "updates": self.updates, "rollbacks": self.rollbacks}, str(self._ckpt))
        except Exception:  # noqa: BLE001
            pass

    def _loop(self) -> None:
        try:
            self._load()
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
            return
        interval = 1.0 / max(1e-3, float(self.cfg.tick_hz))
        while not self._stop.is_set():
            t0 = time.time()
            try:
                with self._lock:
                    self._tick_once(allow_update=False)   # 心跳：维持工作空间
            except Exception as e:  # noqa: BLE001
                self.error = f"{type(e).__name__}: {e}"
                return
            dt = time.time() - t0
            if dt < interval:
                time.sleep(interval - dt)

    # ------------------------------------------------------------------ 快照
    def snapshot(self) -> dict:
        with self._lock:
            return {"enabled": self.enabled, "loaded": self.loaded, "tick": self.tick,
                    "updates": self.updates, "rollbacks": self.rollbacks,
                    "learns": self.learns, "last_learn": dict(self.last_learn),
                    "embed": self.embed_mode, "loss": round(self.loss, 4),
                    "recon": round(self.recon, 4), "reward": round(self.reward_loss, 4),
                    "pred_err": round(self.pred_err, 4),
                    "uncertainty": round(self.uncertainty, 4),
                    "self_stability": round(self.self_stability, 4),
                    "source_gate": round(self.source_gate, 4),
                    "intent_norm": round(self.intent_norm, 4), "error": self.error,
                    "trend": self.trend()}
