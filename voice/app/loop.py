"""语音问答循环：耳朵（麦克风+ASR）-> LLM（无人设提示词）-> 嘴巴（TTS -> RVC -> 播放）。

CIM 不是虚拟主播：这里只是一层语音壳。LLM 调用**不带任何人设 system 提示词**，
只做朴素问答；CIM 心智核心以 idle tick 自我运行，回复语音由 ``expression`` 依其状态调制。

组件（CIM / 耳朵 / 摄像头 / 本地 Qwen 服务）都支持**运行时启停**，供总控 GUI 控制。
"""
from __future__ import annotations

import json
import re
import threading
from typing import Callable

from ..config import ShellConfig
from ..core.llm import LLMClient, LocalQwenServer
from ..io import voice as voice_mod
from ..io.camera import CameraSource
from ..io.ears import build_ears
from ..mind.expression import ExpressionController
from ..mind.mind import Mind

#: 触发“自我指涉问答”的关键词（命中才注入内部快照，普通对话不注入）
SELF_REPORT_KEYWORDS = (
    "在想什么", "你在想", "你在思考什么", "想的什么", "什么状态", "你是什么状态",
    "内部状态", "你的状态", "你有什么想法", "你在意什么",
)

#: 身份提问关键词（确定性直答，避免底模自称通义千问）
IDENTITY_KEYWORDS = (
    "你是谁", "你叫什么", "你的名字", "你叫啥", "介绍一下你自己", "自我介绍",
    "你是什么模型", "你是哪个模型", "你是哪家", "你是什么ai", "你是什么AI", "你是什么",
)

#: 强制约束：语言层只能转述快照，禁止编造（防退化成“豆包式”即兴）
SELF_REPORT_SYSTEM = (
    "【硬性约束】你只能转述下方CIM内部快照信息，禁止编造、推演、补充任何快照不存在的内容。"
    "禁止拟人化主观感受描述。仅客观翻译快照信息。\n")

#: ReAct 工具调用约定（模型无关：让模型输出一行 JSON 表示要调用的工具）
REACT_SYSTEM = (
    "你可以使用下列工具（仅在确有需要时）：\n{tools}\n"
    "调用格式：只输出一行**合法 JSON**：{{\"tool\": \"工具名\", \"args\": {{...}}}}\n"
    "示例：\n"
    "用户：帮我搜一下今天的新闻\n"
    "助手：{{\"tool\": \"web_search\", \"args\": {{\"query\": \"今天 新闻\"}}}}\n"
    "要求：键名必须用双引号；不要在 JSON 前后加任何文字或说明；\n"
    "收到「[工具结果]」后据此继续；若已足够或不需要工具，直接用自然语言回答。"
)

#: 基础身份（始终作为第一条 system，覆盖 GGUF 模板里默认的 “You are Qwen...”）
BASE_SYSTEM = (
    "你是 CIM 的 CIM 心智核心（本地运行、多模态、边聊边学）。"
    "禁止声称自己是通义千问 / 阿里云 / OpenAI 或任何其它模型；不确定就说不确定。"
)

#: 渲染约束：CIM 定内容，Qwen 只负责措辞（禁止新增/编造/自称其它模型）
RENDER_SYSTEM = (
    "你是 CIM 的 CIM 心智核心的【文本渲染器】。"
    "你的唯一任务：**直接回应【用户刚说】的话**，把下方【内容脚手架】说成一句自然、口语化的中文。\n"
    "硬性规则：\n"
    "1) 很短，像朋友聊天，一句话说完；不要长篇大论；\n"
    "2) 语气贴合【此刻心情】；**禁止客服套话**（如“有什么可以帮你的吗/请问有什么问题/有什么话题想聊”）；\n"
    "3) 只在脚手架信息范围内作答，禁止新增、推演、编造；\n"
    "4) 被问身份时用【你的身份】作答；禁止自称通义千问/阿里云/OpenAI 或任何其它模型；\n"
    "5) 不要照抄记忆原文，不要输出内部数值。"
)


def build_scaffold(user_text: str, state: str, hits: list,
                   commonsense: str = "", mood: str = "") -> str:
    """把 CIM 的身份/心情/状态/记忆检索结果/常识拼成「内容脚手架」交给渲染器。"""
    lines = [
        f"【用户刚说】{user_text}",
        "【你的身份】你是 CIM 的 CIM 心智核心（本地运行、多模态、边聊边学）；"
        "不是通义千问或任何其它模型。",
    ]
    if mood:
        lines.append(f"【此刻心情】{mood}")
    if state:
        lines.append(state)
    if hits:
        lines.append("【CIM 想起的相关内容（仅当与问题相关时参考）】")
        for h in hits:
            lines.append(f"- {h.get('text')}")
    if commonsense:
        lines.append(f"【常识补充（来自常识库）】{commonsense}")
    lines.append("【任务】直接回答【用户刚说】的话；只用上面提供的信息。")
    return "\n".join(lines)


def _norm_args(args: dict) -> dict:
    """规整参数键（小模型常把键写成 'query: ' / ' query ' 等）。"""
    out = {}
    for k, v in (args or {}).items():
        k2 = str(k).strip().strip(":").strip()
        out[k2 or k] = v
    return out


def _parse_tool_call(text: str):
    """从模型输出里解析 {\"tool\":..,\"args\":{..}}；解析不到返回 None（含宽松兜底）。"""
    if not text or '"tool"' not in text:
        return None
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\n?|\n?```$", "", s).strip()
    try:
        obj = json.loads(s)
    except Exception:  # noqa: BLE001
        m = re.search(r'\{.*?"tool".*?\}', s, re.S)
        obj = None
        if m:
            try:
                obj = json.loads(m.group(0))
            except Exception:  # noqa: BLE001
                obj = None
    if isinstance(obj, dict) and obj.get("tool"):
        args = obj.get("args") or obj.get("arguments") or {}
        return str(obj["tool"]), (_norm_args(args) if isinstance(args, dict) else {})
    # 宽松兜底：小模型常把 JSON 写歪（键名多冒号/空格等）
    name_m = re.search(r'"tool"\s*:\s*"([\w_]+)"', s)
    if not name_m:
        return None
    args = {}
    for km, vm in re.findall(r'"([^"]+)"\s*:\s*"([^"]*)"', s):
        k = km.strip().strip(":").strip()
        if k in ("query", "url", "backend", "max_results"):
            args[k] = vm
    return name_m.group(1), args


class VoiceEngine:
    def __init__(self, cfg: ShellConfig, on_event: Callable[[str, str], None] | None = None):
        self.cfg = cfg
        self._on_event = on_event or (lambda kind, msg: None)
        self.llm = LLMClient(cfg.llm)
        self.server = LocalQwenServer(cfg.llm)      # 本地 Qwen 服务进程管理
        self.mind = Mind(cfg.cim)
        self.expression = ExpressionController()
        self.ears = None                            # 按需创建（start_ears）
        self.camera = None                          # 按需创建（start_camera）
        self._rvc = None
        self._rvc_lock = threading.Lock()
        self._history: list[dict] = []
        self._busy = threading.Lock()
        self.tools = None
        self._gate = None
        self.approver = None                     # callback(name, level, args)->bool（GUI 设置）
        self.memory = None
        if cfg.memory.enable:
            from ..memory import MemoryStore

            self.memory = MemoryStore(cfg.memory.path, max_records=cfg.memory.max_records)
        self.setup_tools()

    def setup_tools(self) -> None:
        """按 ``cfg.tools.enable`` 组装/关闭 Agency 工具层（含 commonsense）。"""
        if not self.cfg.tools.enable:
            self.tools = None
            self._gate = None
            return
        from ..tools import Audit, PermissionGate, ToolSpec, build_registry

        self._gate = PermissionGate(self.cfg.tools, self._approve)
        extra = [ToolSpec(
            "commonsense", "read",
            "向常识库（本地 Qwen）咨询一个事实性问题，返回一句话常识。",
            {"type": "object",
             "properties": {"question": {"type": "string"}},
             "required": ["question"]}, self._commonsense)]
        self.tools = build_registry(self.cfg.tools, self._gate, Audit(), extra_tools=extra)

    def _commonsense(self, args: dict) -> dict:
        q = str(args.get("question", "")).strip()
        if not q:
            return {"error": "缺少 question"}
        return {"answer": self.llm.chat(
            [{"role": "user", "content": f"只回答一个事实要点（一句话）：{q}"}]).strip()}

    def _approve(self, name: str, level: str, args: dict) -> bool:
        if self.approver is not None:
            return bool(self.approver(name, level, args))
        self._emit("error", f"工具 {name}（{level}）需批准，但无审批回调 → 拒绝")
        return False

    # ------------------------------------------------------------------ 生命周期
    @property
    def running(self) -> bool:
        return self.mind.running

    def start(self) -> None:
        self.mind.start()
        if self.cfg.ears.enable:
            self.start_ears()
        if self.cfg.camera.enable:
            self.start_camera()
        self._emit("status", "内核已启动")

    def stop(self) -> None:
        self.stop_camera()
        self.stop_ears()
        self.mind.stop()
        self.server.stop()
        with self._rvc_lock:
            if self._rvc is not None:
                try:
                    self._rvc.close()
                except Exception:  # noqa: BLE001
                    pass
                self._rvc = None
        self._emit("status", "内核已停止")

    # ------------------------------------------------------------------ 组件：耳朵
    def start_ears(self) -> None:
        if self.ears is not None:
            return
        self.ears = build_ears(self.cfg, self._on_transcript, on_audio=self.mind.observe_audio)
        self.ears.start()
        self._emit("status", f"耳朵：{self.ears.status}")

    def stop_ears(self) -> None:
        if self.ears is None:
            return
        self.ears.stop()
        self.ears = None
        self._emit("status", "耳朵：已停止")

    # ------------------------------------------------------------------ 组件：摄像头
    def start_camera(self) -> None:
        if self.camera is not None:
            return
        cam = CameraSource(self.cfg.camera.device, self.cfg.camera.fps)
        try:
            cam.start(self.mind.observe_vision)
        except Exception as e:  # noqa: BLE001
            self._emit("error", f"摄像头启动失败：{e}")
            return
        self.camera = cam
        self._emit("status", f"摄像头：{cam.status}")

    def stop_camera(self) -> None:
        if self.camera is None:
            return
        self.camera.stop()
        self.camera = None
        self._emit("status", "摄像头：已停止")

    # ------------------------------------------------------------------ 组件：Qwen 服务
    def start_server(self, wait: bool = True) -> bool:
        ok = self.server.start(wait=wait)
        self._emit("status", f"Qwen 服务：{self.server.status_text()}")
        return ok

    def stop_server(self) -> None:
        self.server.stop()
        self._emit("status", "Qwen 服务：已停止")

    # ------------------------------------------------------------------ 组件：CIM
    def reload_mind(self) -> None:
        self.mind.reload()
        self._emit("status", "CIM：已重载权重")

    def save_mind(self) -> None:
        self.mind.save()
        self._emit("status", "CIM：已保存权重")

    # ------------------------------------------------------------------ 对话
    def handle_text(self, text: str, source: str = "text") -> str:
        text = (text or "").strip()
        if not text:
            return ""
        self._emit("user", text)
        self.mind.observe(text, role="world")         # 用户输入 -> CIM（来源=world）
        cv_user = self.mind.content_vector()
        if self.cfg.cim.self_report and self._wants_identity(text):
            reply = self._identity_reply()            # 身份提问：由 CIM 事实直答（确定性）
        elif self.cfg.cim.output_mode == "qwen_render":
            reply = self._render_reply(text)          # CIM 定内容，Qwen 只渲染
        else:
            reply = self._chat_with_tools(self._build_messages(text))
        self._history.append({"role": "user", "content": text})
        self._history.append({"role": "assistant", "content": reply})
        del self._history[:-20]
        self.mind.observe(reply, role="self")         # 自身回复 -> CIM（来源=self，触发学习）
        self._remember(text, cv_user, "world")
        self._remember(reply, self.mind.content_vector(), "self")
        self._emit("reply", reply)
        ll = self.mind.last_learn or {}
        if ll.get("applied"):                          # 对话推动的学习效果
            self._emit("learn", f"本轮学习 recon {ll.get('recon_before')}→"
                                f"{ll.get('recon_after')}  loss {ll.get('loss0')}→"
                                f"{ll.get('loss1', '-')}")
        line = self._cim_line()                       # A：聊天区可见 CIM 状态
        if line:
            self._emit("cim", line)
        return reply

    def _build_messages(self, text: str) -> list[dict]:
        messages = [{"role": "system", "content": BASE_SYSTEM}] + list(self._history[-10:])
        note = self._style_note()
        if note:
            messages.append({"role": "system", "content": note})
        # 自我指涉：命中关键词（或调试开关）才注入内部快照，普通对话不注入
        if self.cfg.cim.self_report and (self.cfg.cim.self_report_always
                                         or self._wants_self_report(text)):
            snap = self.mind.describe_state()
            if snap:
                messages.append({"role": "system", "content": SELF_REPORT_SYSTEM + snap})
                self._emit("status", "已注入 CIM 内部快照（自我指涉）")
        messages.append({"role": "user", "content": text})
        return messages

    # ------------------------------------------------------------------ 渲染式输出（CIM 定内容）
    def _render_reply(self, text: str) -> str:
        cv = self.mind.content_vector()
        hits = []
        if self.memory is not None and cv is not None:
            hits = self.memory.search(cv, k=int(self.cfg.memory.top_k))
            if not hits:                              # CIM 空间漂移时按 bge 回退
                hits = self.memory.search(self.mind.encode(text), k=int(self.cfg.memory.top_k),
                                          space="bge")
        state = self.mind.describe_state()
        cs = self._maybe_commonsense(text, hits)
        scaffold = build_scaffold(text, state, hits, cs, mood=self._mood())
        self._emit("status", f"渲染模式：检索到 {len(hits)} 条记忆"
                             f"{'，含常识补充' if cs else ''}")
        return self.llm.chat([{"role": "system", "content": RENDER_SYSTEM},
                              {"role": "user", "content": scaffold}],
                             temperature=0.5, max_tokens=80).strip()

    def _mood(self) -> str:
        """由 CIM 状态推导一句「此刻心情」（供渲染语气）。"""
        pe, unc = self.mind.pred_err, self.mind.uncertainty
        if pe > 0.02:
            return "有点意外（刚遇到没预料到的东西）"
        if unc > 0.6:
            return "有些迟疑、不太确定"
        return "平静、专注"

    def _maybe_commonsense(self, text: str, hits: list) -> str:
        """CIM 没有相关记忆、且用户像在问事实时，向常识库(Qwen)取一句。"""
        if not self.cfg.render.use_commonsense or hits:
            return ""
        if not self.llm.configured():
            return ""
        try:
            return self.llm.chat(
                [{"role": "user", "content": f"只回答一个事实要点（一句话）：{text}"}]).strip()
        except Exception:  # noqa: BLE001
            return ""

    def _remember(self, text: str, cv, role: str) -> None:
        if self.memory is None or not self.cfg.memory.write:
            return
        self.memory.add(text, bge=self.mind.encode(text), cim=cv, role=role)

    def _wants_self_report(self, text: str) -> bool:
        return any(k in text for k in SELF_REPORT_KEYWORDS)

    def _wants_identity(self, text: str) -> bool:
        return any(k in text for k in IDENTITY_KEYWORDS)

    def _identity_reply(self) -> str:
        """身份直答：由 CIM 的事实生成，避免底模自称通义千问。"""
        self._emit("status", "身份提问：由 CIM 事实直答")
        return (f"我是 CIM 的 CIM 心智核心——本地运行、多模态、边聊边学的智能体"
                f"（当前第 {self.mind.tick} 步、已学习 {self.mind.learns} 次）。"
                f"常识与措辞用本地语言模型，但内容与学习由 CIM 自己负责。")

    def _chat_with_tools(self, messages: list[dict]) -> str:
        """ReAct 工具循环：模型输出 JSON 工具调用 → 执行 → 回填 → 直到给出最终答复。"""
        if self.tools is None:
            return self.llm.chat(messages)
        specs = self.tools.specs()
        doc = "\n".join(
            f"- {s['function']['name']}: {s['function']['description']} "
            f"参数 {json.dumps(s['function']['parameters'].get('properties', {}), ensure_ascii=False)}"
            for s in specs)
        work = [{"role": "system", "content": REACT_SYSTEM.format(tools=doc)}] + list(messages)
        max_steps = max(1, int(self.cfg.tools.max_steps))
        for _ in range(max_steps):
            content = self.llm.chat(work, temperature=0.0)
            call = _parse_tool_call(content)
            if call is None:
                return content
            name, args = call
            self._emit("tool", f"调用 {name} {args}")
            res = self.tools.call(name, args)
            self._emit("tool", f"{name} -> " +
                       ("ok" if res.get("ok") else str(res.get("error"))))
            payload = json.dumps(res, ensure_ascii=False)[:4000]
            work.append({"role": "assistant", "content": content})
            work.append({"role": "user", "content": f"[工具 {name} 结果]\n{payload}"})
            self.mind.observe(payload, role="world")     # 工具结果进 CIM
        return self.llm.chat(work)

    def _style_note(self) -> str:
        """把 CIM 状态转成**语气要求**（不报数字，避免被复述）。"""
        if not (self.mind.enabled and self.mind.loaded):
            return ""
        pe, unc = self.mind.pred_err, self.mind.uncertainty
        if pe > 0.02:
            tone = "语气简短、略带惊讶"
        elif unc > 0.6:
            tone = "语气谨慎，可坦率表示不确定"
        else:
            tone = "语气自然平稳"
        return f"（表达要求：{tone}；不要输出任何内部数值或状态说明。）"

    def _cim_line(self) -> str:
        s = self.mind.snapshots[-1] if self.mind.snapshots else None
        if not s:
            return ""
        ll = self.mind.last_learn or {}
        learn = ""
        if ll.get("applied"):
            learn = f" 学习 recon {ll.get('recon_before')}→{ll.get('recon_after')}"
        return (f"tick={s['tick']} pred_err={s['pred_err']:.4f} unc={s['uncertainty']:.2f} "
                f"焦点{'延续' if s['focus_cos'] >= 0.8 else '切换'} "
                f"自我{'稳定' if s['self_stability'] >= 0.8 else '漂移'} "
                f"来源={s['role']}(gate={s['source_gate']:.2f}){learn}")

    def say(self, text: str) -> None:
        text = (text or "").strip()
        if not text or not self.cfg.voice.enable:
            return
        style = self.expression.style(self.mind.pred_err, self.mind.uncertainty)
        self._emit("style", f"{style.emotion} rate={style.rate} pitch={style.pitch} "
                            f"vol={style.volume}")
        try:
            path = voice_mod.synth_with_config(self.cfg, text, style)
        except Exception as e:  # noqa: BLE001
            self._emit("error", f"语音合成失败（保留文字回复）：{e}")
            return
        if self.cfg.rvc.enable:
            path = self._apply_rvc(path)
        try:
            voice_mod.play(path)
        except Exception as e:  # noqa: BLE001
            self._emit("error", f"播放失败：{e}")

    def _apply_rvc(self, path):
        try:
            from ..io import rvc as rvc_mod

            with self._rvc_lock:
                if self._rvc is None:
                    self._rvc = rvc_mod.get_worker(self.cfg.rvc.root)
                out = path.with_name(path.stem + "-rvc.wav")
                self._rvc.convert(path, out, model=self.cfg.rvc.model,
                                  f0_up=self.cfg.rvc.f0_up, f0_method=self.cfg.rvc.f0_method,
                                  index_rate=self.cfg.rvc.index_rate, index=self.cfg.rvc.index)
                return out
        except Exception as e:  # noqa: BLE001
            self._emit("error", f"RVC 失败，改用原声：{e}")
            return path

    def respond(self, text: str, source: str = "text") -> str:
        """同步：对话 + 朗读。"""
        with self._busy:
            reply = self.handle_text(text, source=source)
            self.say(reply)
            return reply

    def respond_async(self, text: str, source: str = "text") -> None:
        threading.Thread(target=self.respond, args=(text, source), daemon=True).start()

    # ------------------------------------------------------------------ 耳朵回调
    def _on_transcript(self, text: str) -> None:
        self.respond_async(text, source="voice")

    # ------------------------------------------------------------------ 状态
    def snapshot(self) -> dict:
        return {
            "llm": self.llm.status_text(),
            "server": self.server.status_text(),
            "ears": (self.ears.status if self.ears is not None else "未启用"),
            "camera": (self.camera.status if self.camera is not None else "未启用"),
            "voice": ("启用" if self.cfg.voice.enable else "关闭"),
            "rvc": ("启用" if self.cfg.rvc.enable else "关闭"),
            "tools": ("启用" if self.tools is not None else "关闭"),
            "memory": (f"{len(self.memory)} 条" if self.memory is not None else "关闭"),
            "mode": self.cfg.cim.output_mode,
            "kernel": ("运行" if self.mind.running else "停止"),
            "cim": self.mind.snapshot(),
        }

    def _emit(self, kind: str, msg: str) -> None:
        try:
            self._on_event(kind, msg)
        except Exception:  # noqa: BLE001
            pass
