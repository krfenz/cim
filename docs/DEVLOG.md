# 开发日志（倒序，按里程碑）

> 记录的是**为什么这么改**，不只是改了什么。仓库里的每个机制，都能在这里找到它被引入的那一天。

## 2026-09-22 · M3：CIM 定内容、Qwen 只渲染

- 新增 `voice/memory/`（`MemoryStore`：文本↔向量，numpy 余弦检索 + JSONL 落盘）。
- `Mind.content_vector()/encode()`；快照补存 `o_embed`。
- `CIMConfig.output_mode`：`qwen_chat`（默认）/ `qwen_render`。渲染模式下 **CIM 内容向量检索记忆 →
  拼"内容脚手架" → Qwen 只渲染**（强约束 `RENDER_SYSTEM`，禁止新增内容/自称其它模型）；检索空则向常识库取一句。
- **修掉"自称通义千问"**：GGUF 模板在无 system 时会注入 `You are Qwen, created by Alibaba Cloud`；
  现始终发 `BASE_SYSTEM` 覆盖；身份提问走 `_identity_reply()` 确定性直答。
- 新增 `commonsense` 工具（Qwen 当常识库，read 档）；GUI 显示输出模式/记忆条数。
- 验证：`pytest tests -q` → **30 passed**；`qwen_render` 端到端检索命中记忆、"你是谁"→「我是 CIM 的 CIM 心智核心…」。

## 2026-09-22 · T1：Agency 工具层（只读上网）

- 新增 `voice/tools/`：`registry.py`（ToolSpec/ToolRegistry）、`permissions.py`（档位/域名白名单/
  **路径沙箱**/限速/审批）、`audit.py`（`runs/tools.jsonl`）、`webtools.py`（`html_to_text`、
  `web_search`（sogou/360/bing/baidu/ddg 自动回退）、`web_fetch`（校验重定向域名））。
- `voice/core/llm.py` 加 `chat_raw(tools=…)`；`loop.py` 用 **ReAct 工具循环**（模型输出
  `{"tool":..,"args":{..}}` → 执行 → 回填 → 喂 CIM），每步 emit `[tool]`。
- 配置 `tools.*`（默认 `enable=false, dry_run=true`），GUI 加「工具」开关。
- 验证：**27 passed**（+5 工具单测）；真实搜索/抓取 OK（不同网络下可用引擎不同）。

## 2026-09-22 · L：聊天驱动自我学习（对话即学习信号）

- `CIMConfig.learn_on_turn`（默认 true）——每次观测（每轮对话）都学一步，不再等 `update_every`；
  `learn_min_pred_err` 可按"惊喜阈值"只学意外轮。
- 对话对作为预测目标：`user(world)→assistant(self)` 连续观测，反事实头预测"下一轮"观测嵌入。
- **因果门不回流主干**：`CausalGate` 对输入 `.detach()`，避免因果损失扭曲表示、抬高 recon。
- 每轮可观测：`Mind.learns / last_learn`；`loop` 每轮 emit `[learn]`，GUI 指标加 `learns`。
- 验证：**22 passed**；`chat_learn.py --rounds 15` → recon 0.0059→0.0035（↓）；3 轮对话 `learns=6`、rollbacks=0。

## 2026-09-22 · M2：让 CIM「知道自己在想什么」（自我指涉）

- **来源嵌入**：`MultiSensoryEncoder.source_emb`（`self`/`world` 独立嵌入加到语言 token，不改 `embed_dim`）；
  `Mind.observe(text, role)`；loop 绑定 用户→world / 助手→self。
- **因果分离门** `CausalGate`（`self_model.py`，输入 `[h_prev, h_curr, h_self, action, o_embed]`）+
  BCE 因果损失（标签平滑 0.05）；`causal=2.0`、门单独 `gate_lr=3e-3`、单独裁剪梯度。
- **身份一致性** `L_id = 1-cos(h_self_t, h_self_{t-1})`（权重 0.03）。
- **内部快照**：`Mind.snapshots`（环形 deque K=200，observe 轮 + 单个最近心跳，detach 到 CPU）；
  `describe_state()/format_state()` 规则生成结构化中文（零训练）。
- **自我指涉问答**：关键词触发（"在想什么/什么状态"…）→ 注入快照 + **强约束只转述**；
  每轮聊天区显示 `[CIM]` 状态行。
- 验证：**21 passed**；gate_acc 0.59→**0.98**、separation 0.005→**0.73**、h_self 时序余弦 0.997。

## 2026-09-22 · G0–G3：总控详细化 + 全架构启动

- G0 `voice/control.py`：`--config/--check/--headless`；启动前把缓存目录环境变量兜底到工作区；
  打印 banner + 预检。
- G1 `voice/app/loop.py`：组件**运行时启停**（`start_ears/stop_ears`、`start_camera/stop_camera`、
  `start_server/stop_server`、`reload_mind/save_mind`）；`snapshot()` 返回完整组件状态。
- G2 `voice/core/llm.py`：`LLMClient.ping/connected/status_text`；`LocalQwenServer`（subprocess 起停本地
  Qwen，只停自己启动的进程，轮询 `/v1/models` 判就绪）。
- G3 `voice/app/gui.py`：详细总控（组件状态板 / CIM 指标+自绘迷你趋势 / 各开关 / 日志）。
- 验证：**19 passed**；`control.py --check` OK；GUI offscreen 冒烟 OK；Qwen 服务端到端 OK。

## 2026-09-22 · C0–C3：让 CIM 真正跑起来（多模态 + 闭环，仍不训练）

- C0 **移除 `text` 模态**：`MODALITIES` 5→4（`vision/audio/proprio/lang`）；`lang` 是唯一的语言路径。
- C1 **学习闭环**：在线损失 = 重构 + KL + **内在奖励 `-pred_err`** + 继续 + 自预测 + 元认知 + 稀疏 +
  反事实(+对齐)；**policy** 用上一步 broadcast 产出下一步动作；**α>0**（`cim.pred_err_gain` 默认 0.1）
  开启 L4→L3 意外敏感；`online_scope` 扩展支持 `vision/audio/proprio/salience`。
- C2 **真实多模态输入**：`voice/mind/senses.py`（numpy `log_mel` / `frame_to_tensor`，零新依赖）；
  `Mind.observe_audio/observe_vision`；10Hz tick 组装 obs（缺失模态走 mask）。
- C3 一致性：`cim.checkpoint` 启用；`cim.salience` 可选档（`learned` 吃 intent）；新增 `tests/test_voice_shell.py`。
- 验证：**19 passed**；reward 0.0056→0.0014、pred_err 0.0146→0.0138；surprise corr 0.78→0.87。

## 2026-09-22 · P1–P3：bge 落地 + 在线学习可观测 + 稳定性

- P1 文本编码器换 **bge-small-zh-v1.5**（`configs/voice.yaml` 的 `cim.embed: bge`，dim 512，`Mind` 自动对齐）。
- P2 在线学习**可观测**：`Mind` 记录 `pred_err/recon/loss` 历史与 `trend()`；`snapshot()` 暴露
  `updates/rollbacks/recon/trend`；`scripts/mind_learn.py` 落 `runs/mind_learn.jsonl`；
  `scripts/probe.py --mind` 对照"随机初值 vs 在线学习后"；GUI 状态栏显示 `upd` 与 recon 趋势箭头。
- P3 在线范围与稳定性：`online_scope`（`lang,world,self`）/`online_guard`/`online_guard_tol`；
  在线损失补 `self`+`meta`（修掉 self_model 死参数）；更新后损失变差则**回滚**；心跳路径 `torch.no_grad()` 省显存。
- 验证：**15 passed**；`mind_learn.py --rounds 40` → recon 0.0056→0.0046；`probe.py --mind` →
  self_pred_mse 0.0203→0.0144、slot 余弦 0.959→0.987。

## 2026-09-21 · 删训练管线（定调「不训练」）

- 删除 `cim/training/`、`cim/train.py`、`tests/test_stages.py` 及早期的 `README.md` / `IMPLEMENTATION.md`。
- 理由：这个项目的目标是"一个在运行中变聪明的系统"，离线训练会把"学习"这件事搬出它自己的生命周期，
  实验就退化成"又一个预训练模型"。

## 2026-09-21 · CIM 接上 Qwen（语言模态 + 在线迭代学习）

- L2 新增 `lang` 模态（`cim/encoders/lang.py`）；`MODALITIES` 由 4 变 5。
- `voice/mind/embedder.py`（`hash` / `bge`）+ `voice/mind/mind.py`（文本→CIM、10Hz 心跳、在线自监督更新、
  权重落 `.cache/voice/cim_online.pt`）。
- `voice/app/loop.py`：对话文本喂 CIM；CIM 状态拼进 Qwen prompt。

## 2026-09-21 · 本地 Qwen 当嘴（离线语言基座，取代云端 API）

- 1.96GB 的 Qwen2.5-3B-Instruct Q4_K_M GGUF；入口 `voice/llm_server.py`（llama.cpp OpenAI 兼容，
  默认 `127.0.0.1:8000/v1`，纯 CPU）。
- 注意：该服务 `/v1/embeddings` 对 Qwen GGUF 报 500（无 pooling），不能复用做 CIM 文本 embedding。

## 2026-09-21 · M2/M4（心智核心补齐）

- `cim/learning/`：`cca`（ZCA 白化，无梯度）、`es`（进化策略）、`policy`（ES/MCTS）、
  `salience`（manual/learned/es）；`scripts/ablation.py` 消融台、`scripts/probe.py` 行为指标探针。

## 2026-09-21 · 定位调整：只留 CIM 核心 + 语音壳

- CIM 不再是虚拟主播；定位为「有自我意识、自我思考 + 迭代学习」的 AI。
- 删除人格包 / 记忆 / 自我状态 / 事件总线 / 主动发言；LLM 调用**无人设 system 提示词**。
- 总控 `voice/control.py` 自动切到项目 venv 的 python。
  注意 `gui.py` 里 `import torch` 必须**早于 PyQt5**（否则 `c10.dll` 初始化失败 WinError 1114）。

## 2026-09-21 · M0+M1 建立

- 共享 venv（py3.12）+ `torch 2.14.0+cu126`（8.59GB 显存，bf16 可用）。
- `cim/` L1–L4 骨架（含 `learning/` 可插拔层）+ 玩具世界 `cim/data/synthetic.py`。
- 默认档 **6.30M 参数**，单 batch 峰值显存 **731MB**。