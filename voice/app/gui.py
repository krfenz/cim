"""CIM 详细总控（深色主题）：一个窗口看/控整套架构。

布局：
    顶栏：标题 + 启动全部/停止全部 + 彩色组件状态灯
    左栏：组件开关 / Qwen 服务 / CIM 保存·重载 / CIM 指标 / 迷你趋势
    右栏：对话（用户·AI·CIM·学习分色） + 日志

注意：必须在导入 PyQt5 之前先导入 torch（否则 c10.dll 初始化失败 WinError 1114）。
"""
from __future__ import annotations

import sys
import threading

import torch  # noqa: F401  （必须早于 PyQt5）

from PyQt5.QtCore import QObject, QPointF, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PyQt5.QtWidgets import (
    QApplication, QCheckBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
    QMainWindow, QPlainTextEdit, QPushButton, QSplitter, QTextEdit, QVBoxLayout, QWidget,
)

from ..config import ROOT, ShellConfig, load_config
from .loop import VoiceEngine

# ------------------------------------------------------------------ 样式
QSS = """
QMainWindow, QWidget { background:#11151b; color:#d6dee8;
    font-family:"Microsoft YaHei UI","Segoe UI",sans-serif; font-size:13px; }
QGroupBox { border:1px solid #28313d; border-radius:9px; margin-top:12px; padding:10px 10px 8px 10px; }
QGroupBox::title { subcontrol-origin: margin; left:12px; padding:0 6px; color:#8ba3bd; font-weight:600; }
QPushButton { background:#1d2732; border:1px solid #33414f; border-radius:7px; padding:7px 12px; color:#d6dee8; }
QPushButton:hover { background:#26323f; border-color:#41566b; }
QPushButton:pressed { background:#151d26; }
QPushButton:disabled { color:#57646f; background:#161c23; border-color:#232c36; }
QLineEdit, QTextEdit, QPlainTextEdit { background:#0d1218; border:1px solid #28313d;
    border-radius:7px; padding:4px; selection-background-color:#2d6cdf; }
QCheckBox { spacing:7px; padding:3px; }
QCheckBox::indicator { width:15px; height:15px; border:1px solid #3a4655; border-radius:4px; background:#0d1218; }
QCheckBox::indicator:checked { background:#2d6cdf; border-color:#2d6cdf; }
QSplitter::handle { background:#1a212a; width:4px; }
QScrollBar:vertical { background:#0d1218; width:10px; margin:0; }
QScrollBar::handle:vertical { background:#2c3744; border-radius:5px; min-height:24px; }
QScrollBar::add-line, QScrollBar::sub-line { height:0; }
"""


class Bridge(QObject):
    event = pyqtSignal(str, str)


class Chip(QLabel):
    """彩色状态灯。"""

    _COLORS = {
        "on":   ("#12351f", "#3ddc84"),
        "off":  ("#1a2029", "#6b7887"),
        "warn": ("#3a2f12", "#f0b429"),
        "err":  ("#3a1616", "#ff6b6b"),
    }

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.set_state("-", "off")

    def set_state(self, value: str, level: str) -> None:
        bg, fg = self._COLORS.get(level, self._COLORS["off"])
        self.setText(f"● {self.title}  {value}")
        self.setStyleSheet(
            f"background:{bg}; color:{fg}; border:1px solid {fg}55;"
            f"border-radius:11px; padding:4px 12px; font-weight:600;")


class Spark(QWidget):
    """迷你多序列趋势图（自绘，含网格/图例/极值）。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumHeight(130)
        self.series: list[tuple[str, str, list[float]]] = []

    def set_series(self, series) -> None:
        self.series = series
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = self.rect()
        p.fillRect(r, QColor("#0d1218"))
        p.setPen(QPen(QColor("#1f2833"), 1))
        p.drawRoundedRect(r.adjusted(0, 0, -1, -1), 7, 7)

        pad_l, pad_r, pad_t, pad_b = 40, 10, 22, 16
        w = max(1, self.width() - pad_l - pad_r)
        h = max(1, self.height() - pad_t - pad_b)

        # 网格
        p.setPen(QPen(QColor("#1b232d"), 1, Qt.DotLine))
        for i in range(5):
            y = pad_t + h * i / 4
            p.drawLine(pad_l, int(y), pad_l + w, int(y))

        drawn = False
        for idx, (name, color, vals) in enumerate(self.series):
            if len(vals) < 2:
                continue
            drawn = True
            lo, hi = min(vals), max(vals)
            rng = (hi - lo) or 1.0
            pen = QPen(QColor(color), 2)
            p.setPen(pen)
            poly = QPolygonF()
            for i, v in enumerate(vals):
                x = pad_l + w * i / (len(vals) - 1)
                y = pad_t + h * (1 - (v - lo) / rng)
                poly.append(QPointF(x, y))
            p.drawPolyline(poly)
            # 图例
            p.setPen(QPen(QColor(color)))
            p.setFont(QFont("Consolas", 9))
            p.drawText(pad_l + 2, 14 + idx * 12, f"{name} {vals[-1]:.4f}  (min {lo:.4f})")

        if not drawn:
            p.setPen(QPen(QColor("#5a6a7a")))
            p.drawText(r, Qt.AlignCenter, "趋势样本不足")
        p.end()


class ControlCenter(QMainWindow):
    def __init__(self, cfg: ShellConfig, cfg_path: str = ""):
        super().__init__()
        self.cfg = cfg
        self.cfg_path = cfg_path
        self.setWindowTitle("CIM 总控 · CIM 心智核心")
        self.resize(1120, 760)
        self.bridge = Bridge()
        self.bridge.event.connect(self._on_event)
        self.engine = VoiceEngine(cfg, on_event=lambda k, m: self.bridge.event.emit(k, m))
        self._build_ui()
        self._timer = QTimer(self)
        self._timer.timeout.connect(self._refresh)
        self._timer.start(1000)
        self._append("system", "就绪。点「启动全部」= 本地 Qwen 服务 + CIM + 朗读；"
                               "耳朵/摄像头按勾选。聊天每轮都会学习（见 [学习] 行）。")

    # ------------------------------------------------------------------ UI
    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 12, 12, 12)
        outer.setSpacing(10)

        # 顶栏
        top = QHBoxLayout()
        title = QLabel("CIM")
        title.setStyleSheet("font-size:20px; font-weight:800; color:#e8eef6;")
        sub = QLabel("多模态 · 自我表征 · 对话驱动学习")
        sub.setStyleSheet("color:#6f8194; padding-top:6px;")
        top.addWidget(title)
        top.addWidget(sub)
        top.addStretch(1)
        self.btn_all = QPushButton("▶ 启动全部")
        self.btn_all.clicked.connect(self._start_all)
        self.btn_stop = QPushButton("■ 停止全部")
        self.btn_stop.clicked.connect(self._stop_all)
        top.addWidget(self.btn_all)
        top.addWidget(self.btn_stop)
        outer.addLayout(top)

        # 状态灯
        chips = QHBoxLayout()
        chips.setSpacing(8)
        self.chips: dict[str, Chip] = {}
        for key, text in (("server", "Qwen服务"), ("llm", "LLM"), ("kernel", "CIM内核"),
                          ("ears", "耳朵"), ("camera", "摄像头"), ("voice", "朗读"),
                          ("rvc", "RVC"), ("tools", "工具")):
            c = Chip(text)
            self.chips[key] = c
            chips.addWidget(c)
        chips.addStretch(1)
        outer.addLayout(chips)

        # 主体：左右分栏
        split = QSplitter(Qt.Horizontal)
        split.addWidget(self._build_left())
        split.addWidget(self._build_right())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([380, 720])
        outer.addWidget(split, 1)

    def _build_left(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 6, 0)
        v.setSpacing(10)

        # 组件控制
        g_ctrl = QGroupBox("组件控制")
        grid = QGridLayout(g_ctrl)
        self.btn_server = QPushButton("启动 Qwen 服务")
        self.btn_server.clicked.connect(self._toggle_server)
        self.btn_save = QPushButton("保存 CIM")
        self.btn_save.clicked.connect(lambda: self._bg(self.engine.save_mind))
        self.btn_reload = QPushButton("重载 CIM")
        self.btn_reload.clicked.connect(lambda: self._bg(self.engine.reload_mind))
        grid.addWidget(self.btn_server, 0, 0, 1, 2)
        grid.addWidget(self.btn_save, 1, 0)
        grid.addWidget(self.btn_reload, 1, 1)

        self.chk_ears = QCheckBox("耳朵（麦克风+ASR）")
        self.chk_ears.setChecked(self.cfg.ears.enable)
        self.chk_ears.toggled.connect(self._toggle_ears)
        self.chk_cam = QCheckBox("摄像头")
        self.chk_cam.setChecked(self.cfg.camera.enable)
        self.chk_cam.toggled.connect(self._toggle_cam)
        self.chk_speak = QCheckBox("朗读回复")
        self.chk_speak.setChecked(self.cfg.voice.enable)
        self.chk_rvc = QCheckBox("RVC 变声")
        self.chk_rvc.setChecked(self.cfg.rvc.enable)
        self.chk_tools = QCheckBox("工具（上网/抓取，干跑）")
        self.chk_tools.setChecked(self.cfg.tools.enable)
        self.chk_tools.toggled.connect(self._toggle_tools)
        grid.addWidget(self.chk_ears, 2, 0, 1, 2)
        grid.addWidget(self.chk_cam, 3, 0, 1, 2)
        grid.addWidget(self.chk_speak, 4, 0, 1, 2)
        grid.addWidget(self.chk_rvc, 5, 0, 1, 2)
        grid.addWidget(self.chk_tools, 6, 0, 1, 2)
        v.addWidget(g_ctrl)

        # CIM 指标
        g_met = QGroupBox("CIM 指标")
        self.mgrid = QGridLayout(g_met)
        self.mgrid.setHorizontalSpacing(14)
        self.mgrid.setVerticalSpacing(4)
        self.mvals: dict[str, QLabel] = {}
        keys = [("embed", "编码"), ("tick", "tick"), ("updates", "更新"),
                ("learns", "学习"), ("rollbacks", "回滚"),
                ("recon", "重构"), ("reward", "奖励"), ("pred_err", "预测误差"),
                ("uncertainty", "不确定性"), ("intent_norm", "意图"),
                ("self_stability", "自我稳定"), ("source_gate", "来源门")]
        for i, (k, name) in enumerate(keys):
            lab = QLabel(name)
            lab.setStyleSheet("color:#8ba3bd;")
            val = QLabel("-")
            val.setStyleSheet("color:#e8eef6; font-family:Consolas; font-weight:600;")
            self.mgrid.addWidget(lab, i // 2, (i % 2) * 2)
            self.mgrid.addWidget(val, i // 2, (i % 2) * 2 + 1)
            self.mvals[k] = val
        self.m_trend = QLabel("-")
        self.m_trend.setWordWrap(True)
        self.m_trend.setStyleSheet("color:#9fb4c9;")
        self.mgrid.addWidget(self.m_trend, (len(keys) + 1) // 2 + 1, 0, 1, 4)
        v.addWidget(g_met)

        # 趋势
        g_spark = QGroupBox("在线学习趋势（recon / reward / pred_err）")
        sv = QVBoxLayout(g_spark)
        self.spark = Spark()
        sv.addWidget(self.spark)
        v.addWidget(g_spark)
        v.addStretch(1)
        return box

    def _build_right(self) -> QWidget:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(6, 0, 0, 0)
        v.setSpacing(10)

        g_chat = QGroupBox("对话")
        cv = QVBoxLayout(g_chat)
        self.chat = QTextEdit()
        self.chat.setReadOnly(True)
        cv.addWidget(self.chat, 1)
        row = QHBoxLayout()
        self.input = QLineEdit()
        self.input.setPlaceholderText("输入消息，回车发送…")
        self.input.returnPressed.connect(self._send)
        send = QPushButton("发送")
        send.clicked.connect(self._send)
        row.addWidget(self.input, 1)
        row.addWidget(send)
        cv.addLayout(row)
        v.addWidget(g_chat, 3)

        g_log = QGroupBox("日志")
        lv = QVBoxLayout(g_log)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(1500)
        lv.addWidget(self.log)
        v.addWidget(g_log, 2)
        return box

    # ------------------------------------------------------------------ 后台线程
    def _bg(self, fn, *args) -> None:
        threading.Thread(target=fn, args=args, daemon=True).start()

    # ------------------------------------------------------------------ 控制动作
    def _sync_cfg(self) -> None:
        self.cfg.voice.enable = self.chk_speak.isChecked()
        self.cfg.rvc.enable = self.chk_rvc.isChecked()
        self.cfg.ears.enable = self.chk_ears.isChecked()
        self.cfg.camera.enable = self.chk_cam.isChecked()

    def _start_all(self) -> None:
        self._sync_cfg()
        self._append("system", "启动全部：Qwen 服务 + CIM" +
                     (" + 朗读" if self.cfg.voice.enable else ""))
        self.btn_server.setText("停止 Qwen 服务")
        self._bg(self.engine.start_server, True)
        self._bg(self.engine.start)

    def _stop_all(self) -> None:
        self._append("system", "停止全部")
        self._bg(self.engine.stop)
        self.btn_server.setText("启动 Qwen 服务")

    def _toggle_server(self) -> None:
        if self.engine.server.running or self.engine.llm.ping():
            self._bg(self.engine.stop_server)
            self.btn_server.setText("启动 Qwen 服务")
        else:
            self.btn_server.setText("启动中…")
            self._bg(self._start_server_bg)

    def _start_server_bg(self) -> None:
        ok = self.engine.start_server(wait=True)
        self.btn_server.setText("停止 Qwen 服务" if ok else "启动 Qwen 服务")

    def _toggle_ears(self, on: bool) -> None:
        self.cfg.ears.enable = on
        self._bg(self.engine.start_ears if on else self.engine.stop_ears)

    def _toggle_cam(self, on: bool) -> None:
        self.cfg.camera.enable = on
        self._bg(self.engine.start_camera if on else self.engine.stop_camera)

    def _toggle_tools(self, on: bool) -> None:
        self.cfg.tools.enable = on
        self.engine.setup_tools()
        self._append("status", f"工具层：{'启用' if on else '关闭'}"
                     f"{'（干跑）' if on and self.cfg.tools.dry_run else ''}")

    def _send(self) -> None:
        text = self.input.text().strip()
        if not text:
            return
        self.input.clear()
        self._sync_cfg()
        self.engine.respond_async(text, source="text")

    # ------------------------------------------------------------------ 事件 / 状态
    def _on_event(self, kind: str, message: str) -> None:
        self._append(kind, message)

    def _append(self, kind: str, message: str) -> None:
        color = {"user": "#7fb3ff", "reply": "#7ee0a8", "cim": "#b8a6ff",
                 "learn": "#ffb74d", "error": "#ff7a7a", "tool": "#4dd0e1"}.get(kind, "#8a97a6")
        label = {"user": "你", "reply": "AI", "cim": "CIM", "learn": "学习", "tool": "工具",
                 "error": "错误", "status": "状态", "system": "系统", "style": "表现"}.get(kind, kind)
        if kind in ("user", "reply"):
            self.chat.append(f"<span style='color:{color};font-weight:700'>{label}</span>"
                             f"<span style='color:#e8eef6'>：{self._esc(message)}</span>")
        else:
            self.chat.append(f"<span style='color:{color}'>[{label}] {self._esc(message)}</span>")
        self.log.appendPlainText(f"[{label}] {message}")

    @staticmethod
    def _esc(s: str) -> str:
        return (s or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    def _chip_level(self, key: str, val: str) -> str:
        if "错误" in val or "异常" in val:
            return "err"
        if key in ("server", "llm"):
            return {"已连接": "on", "已连接(外部)": "on", "启动中": "warn",
                    "未连接": "warn", "未配置": "off"}.get(val, "warn")
        if key == "kernel":
            return "on" if val == "运行" else "off"
        if key in ("ears", "camera"):
            return "on" if val in ("监听中", "采集中") else "off"
        if key in ("voice", "rvc"):
            return "on" if val == "启用" else "off"
        if key == "tools":
            return "on" if val == "启用" else "off"
        return "off"

    def _refresh(self) -> None:
        snap = self.engine.snapshot()
        for key, chip in self.chips.items():
            val = snap.get(key, "-")
            chip.set_state(val, self._chip_level(key, val))

        cim = snap["cim"]
        if cim.get("error"):
            self.mvals["embed"].setText("异常")
        for k, lab in self.mvals.items():
            if k == "embed":
                lab.setText(str(cim.get("embed", "-")))
            elif k in cim:
                lab.setText(str(cim[k]))
        tr = cim.get("trend") or {}
        extra = f"输出={snap.get('mode', '-')}　记忆={snap.get('memory', '-')}　"
        if tr:
            self.m_trend.setText(
                extra +
                f"重构 {tr['recon_first']}→{tr['recon_last']} "
                f"{'↓' if tr['recon_down'] else '↑'}　"
                f"奖励 {tr['reward_first']}→{tr['reward_last']} "
                f"{'↓' if tr['reward_down'] else '↑'}　"
                f"预测误差 {tr['pred_err_first']}→{tr['pred_err_last']} "
                f"{'↓' if tr['pred_err_down'] else '↑'}")
        else:
            self.m_trend.setText(extra + "趋势样本不足（多聊几轮）")

        hist = list(self.engine.mind.hist)[-140:]
        self.spark.set_series([
            ("recon", "#4fc3f7", [r["recon"] for r in hist]),
            ("reward", "#81c784", [r["reward"] for r in hist]),
            ("pred_err", "#ffb74d", [r["pred_err"] for r in hist]),
        ])

    def closeEvent(self, event) -> None:  # noqa: N802
        try:
            self.engine.stop()
        except Exception:  # noqa: BLE001
            pass
        event.accept()


def main(cfg_path: str | None = None) -> int:
    if cfg_path is None:
        cfg_path = sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "configs" / "voice.yaml")
    cfg = load_config(cfg_path)
    app = QApplication(sys.argv)
    app.setStyleSheet(QSS)
    win = ControlCenter(cfg, cfg_path)
    win.show()
    return app.exec_()


if __name__ == "__main__":
    raise SystemExit(main())
