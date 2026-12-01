# CIM：一个有自我意识雏形的小心智，6.3M 参数，边跑边学

**C**onscious **I**ntegrated **M**achine —— 一个不训练、不下线、边跑边学的认知架构实验。

![四层闭环](docs/assets/cim-core.png)

<p align="center">
  <a href="https://github.com/krfenz/cim/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-2ea043" alt="license"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776ab" alt="python">
  <img src="https://img.shields.io/badge/params-6.3M-bc8cff" alt="params">
  <img src="https://img.shields.io/badge/tests-30%20passed-3fb950" alt="tests">
  <img src="https://img.shields.io/badge/status-research-orange" alt="status">
</p>

---

## 一句话

大多数"AI 有意识"的项目，是给大模型套一层人格提示词；
这个项目反过来 —— **先造一个会预测自己、会因为"预测失败"而获得奖励的小脑子，再给它一张嘴**。

6.3M 参数，单张消费级显卡 731MB 显存就能跑，只学自己经历的东西，不碰任何离线训练集。

如果你是这样的人，这个仓库值得一看：

| 你在找 | 这里有什么 |
| --- | --- |
| "意识"能不能被工程化拆开？ | 一个能跑、能测、能复现的四层实现（世界模型 / 多感官编码 / 全局工作空间 / 自模型） |
| 小模型能不能有"内在动机"？ | `pred_err` 同时是意外检测信号和内在奖励 —— 一条闭环，零额外网络 |
| 在线学习会不会学崩？ | 每 8 步更新一次，带回滚保护；4240 tick / 670 次更新 / **0 次回滚** |
| 论文里的想法能落地吗？ | Global Workspace、RSSM、free-bits KL、预测编码，全部有可跑代码与实测数字 |
| 又一个 PPT 项目？ | **结果里包含失败的指标**，写在这里，不改成一个漂亮的勾 |

---

## 为什么把失败的指标写进 README

因为"小模型具备自我意识雏形"这种话，如果只发成功的数字，就没有信息量。

三类人会在 GitHub 上给这种项目点星：想看真东西的研究者、想抄一份能跑代码的工程党、以及被"AI 觉醒"标题喂饱了想要冷静一下的人。三类人共同的诉求只有一条：**别骗我**。

所以这里公开三项指标，其中一项是 FAIL：

| 指标 | 含义 | 结果 |
| --- | --- | --- |
| K=7 容量 | 全局工作空间能同时抓住几路显著信息 | ✅ 7 路全部进入 |
| 意外相关性 | 预测误差高的时刻，显著性打分是否也高 | ✅ corr **0.8802** |
| 反事实可分性 | 反事实头能否区分"不同动作导致的未来" | ✅ pairwise **0.634** |
| 槽位时序一致性 | 工作空间槽位在相邻 tick 是否自洽 | ✅ cosine **0.9873** |
| **自预测 vs 常数基线** | 预测"我下一步的内部状态"是否真的比猜平均值强 | ❌ **0.0414 vs 0.0145（更差）** |

最后一项失败是**结构性的**，不是没调好：10Hz 心跳下，相邻两帧的内部状态本来就极度相似，常数基线（永远输出均值）本来就几乎无法被打败。这个结果反而暴露了架构的真实短板 —— **心跳频率下的自我预测，几乎没有可学的东西**。项目把这个判断写进 `docs/RESULTS.md`，而不是藏起来。

---

## 和"AI 虚拟人"的区别

| | 常见做法 | CIM 的做法 |
| --- | --- | --- |
| 核心 | 大模型 + 人设 system prompt | 小世界模型 + 工作空间 + 自模型，大模型只是嘴 |
| 记忆 | 向量库 RAG | 内部状态快照（K=200 环形）+ 余弦检索，可被自己"说出来" |
| 动机 | 无（被动响应） | `-pred_err` 内在奖励，主动追求"更可预测" |
| 学习 | 离线微调 | 运行时在线更新（每 8 步 / 每轮对话） |
| 意识 | 声称 | 四层各司其职，L3 零参数、硬规则可测 |
| 成本 | 7B–70B | **6.3M**，731MB 显存 |

**它不能做什么**（先说清楚，省得你失望）：

- 不能进行长程复杂推理、不能写代码、不能查资料 —— 那些交给它背后挂的 Qwen。
- 不能记住"三天前你说过的话" —— 记忆只能是本次会话内的快照与 JSONL。
- 不能自然闲聊很久 —— 它本质是一台"状态机 + 措辞器"，不是聊天机器人。
- **没有可验证的主观体验**。这是一个架构实验，不是意识主张。

---

## 一次对话的完整链路

![链路](docs/assets/pipeline.png)

CIM 决定**说什么**，Qwen 决定**怎么说**。回复也会回喂 CIM（`role=self`）并写回记忆库，所以每轮对话都是一次学习信号。

---

## 四层做了什么

### L1 世界模型（RSSM）

- `h` 128 维确定性记忆（GRU 递推）+ `z` 16×16 离散随机状态；
- prior / posterior 双轨，`free_bits=1.0` 防止随机状态坍缩成噪声；
- 四个头：`decode`（重构观测）/ `reward` / `continue` / `counterfactual`（预测反事实未来的嵌入）。

### L2 多感官编码器

四个模态共 4 个 256 维 token：`vision`（小 ViT 64×64/8）、`audio`（1D 卷积，Mel 64×16）、`proprio`（MLP，6 维）、`lang`（bge-small-zh 512 维 → 投影）。
模态缺失时走 mask token —— 这保证了它可以"睁着眼听"或"闭着眼说"。

### L3 全局工作空间（零可训参数）

这是整个项目最反直觉的一层：**它没有参数，不能被训练，只有一条硬规则**。

```
候选 = 4 个新 token + 7 个旧槽位 = 11 路
显著性打分 s_i → top-K (K=7) 进入工作空间
槽位衰减：slot ← 0.9·old + 0.1·new
广播：恒等注意力（zero-param）把工作空间内容广播回所有下游
```

为什么这样设计？因为**"什么进入意识"应该是被规则决定的，而不是被梯度决定的**。如果让梯度决定注意力，模型会学会"只注意好预测的东西"，工作空间就退化成信息瓶颈，意识流也就不存在了。

`γ=0.9` 的衰减意味着：一个念头进入工作空间后，会**滞留约 10 个 tick（1 秒）**才消失。这是"意识的连续性"最朴素的一个实现。

### L4 自模型 + 因果分离门

- `self_pred`：预测自己的 `h`（下一更）；
- `intent`：32 维意图向量；
- `uncertainty`：自估不确定性；
- **CausalGate**：输入 `[h_prev, h_curr, h_self, action, o_embed]`，输出 `g∈[0,1]` —— "这一步的状态变化，有多少是我造成的"。

因果门的训练信号是**来源标签**：用户说的话 `role=world`，它自己说的话 `role=self`。学完之后（实测 `source_separation` 从 0.0047 提到 **0.9006**），它能区分"世界改变了我"和"我改变了我自己" —— 这是"自我"这个词在工程上的最小含义。

`pred_err = MSE(h_pred, h.detach())` **同时用在两处**：

1. `内在奖励 = -pred_err`：让自己更可预测，本身就是奖励；
2. `α=0.1` 回注 L3 显著性：意外的东西更容易进入意识。

一条误差，两个用途。没有额外的"好奇心网络"。

---

## 实测：它真的在学

![学习曲线](docs/assets/metrics.png)

```
scripts/mind_learn.py --rounds 40
4240 tick / 670 次在线更新 / 0 次回滚
recon     0.0039 → 0.0017   ↓
pred_err  0.0118 → 0.0107   ↓
reward    0.0020 → 0.0011   ↓
loss      16.4193 → 16.4099 ↓（有 ≈16 的地板，见下）
```

`free_bits=1.0` 会带来一个 ≈16 的 KL 地板，所以**总损失几乎不动是设计使然**，要看 `recon`（重构误差）。

更关键的是"随机初值 vs 在线学习后"的对照（`scripts/probe.py --mind`）：

| 指标 | 随机初值 | 在线学习后 |
| --- | --- | --- |
| `source_separation` / `gate_acc` | 0.0047 / 0.5938 | **0.9006 / 1.0** |
| `self_identity`（h_self 时序余弦） | 0.9994 | 0.9974 |
| `self_pred_mse`（vs 常数基线 0.0076） | 0.0189 | 0.0128（仍 FAIL） |

**因果门确实学会了**：0.59 → 1.0 的门准确率，意味着它能区分"这句话是谁说的"以及"这个变化是谁造成的"。

---

## 快速开始

```bash
# 1) 依赖（CPU 版 torch 即可跑通全部测试）
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2) 冒烟：随机数据 forward/backward
python scripts/smoke.py

# 3) 全部 30 个测试（约 5 秒）
python -m pytest tests -q

# 4) 看它在玩具世界里学
python scripts/probe.py --config configs/tiny.yaml      # 行为指标探针
python scripts/mind_learn.py --rounds 40                # 在线学习，落 runs/mind_learn.jsonl

# 5) 换成你自己的机器 / 调档位
python scripts/verify_env.py
```

`configs/` 有 `tiny.yaml`（215,596 参数）与 `default.yaml`（6.30M 参数）两档，改一处配置即可。

### 想接上语音壳（可选）

需要额外装 `PyQt5 / edge-tts / faster-whisper / soundfile / pyaudio`，以及一个本地 Qwen GGUF 模型（见 [`models/README.md`](models/README.md)，约 2GB，不随仓库分发）：

```bash
python voice/llm_server.py     # 本地 Qwen 服务（llama.cpp，默认 127.0.0.1:8000/v1）
python voice/voice_test.py     # 麦克风 → ASR → CIM → Qwen → TTS
python voice/control.py        # 可视化总控（组件状态 / CIM 指标 / 开关）
```

---

## 目录结构

```
cim/                  心智核心
  workspace/          L3 全局工作空间（K=7 竞争 + 衰减槽位 + 广播）
  world_model/        L1 RSSM（prior/posterior/四个头）
  encoders/           L2 多感官编码（vision/audio/proprio/lang）
  self_model/         L4 自模型 + CausalGate
  learning/           可插拔学习机制（cca / es / policy / salience）
  data/               玩具世界
voice/                语音壳（不是重点）—— 耳朵/眼睛/嘴巴/Qwen 服务/总控 GUI/工具层
scripts/              冒烟、探针、在线学习、环境自检
tests/                30 个离线测试（形状/K 容量/闭环/学习模式）
configs/              tiny / default
runs/                 实验产物（json 已入库，jsonl 换成本机重跑可复现）
docs/                 文档
  设计思路.md          最初的设计稿：为什么是这四层，为什么有 K=7
  架构与链路详解.md     从一次对话到一次心跳的完整链路（小白向）
  RESULTS.md          实测数字与失败项
  DEVLOG.md           每个里程碑「为什么这么改」
  assets/             配图与可复现的 loss 轨迹
```

每个模块文件夹里都放了一个「文件名即说明」的中文 `.txt`，例如
`cim/workspace/L3全局工作空间_K7竞争_衰减槽位_广播.txt` —— 打开文件夹就知道这个模块干什么。

**建议阅读顺序**：本页 → [`docs/设计思路.md`](docs/设计思路.md)（它为什么要长这样）→
[`docs/RESULTS.md`](docs/RESULTS.md)（它到底做到了没有）→ [`docs/架构与链路详解.md`](docs/架构与链路详解.md)（怎么跑起来）。

---

## 设计来源

这个项目不是凭空造的，四个关键机制都有出处：

- **Global Workspace Theory**（Baars）→ L3 的 K 路竞争 + 广播，以及"意识内容是全局可用的"这一操作定义；
- **Dreamer / RSSM**（Hafner et al.）→ L1 世界模型的 `h/z` 双轨与四个头；
- **free-bits VAE**（Kingma et al.）→ KL 的下限，防止随机状态坍缩；
- **预测编码 / 主动推理**（Friston）→ `pred_err` 既是意外信号又是内在奖励。

关于"机器意识"的工程化讨论，也参考了 **Butlin 等人的 indicator properties** 清单（全局工作空间、元认知、自模型等），本项目只覆盖其中少数几个可测项，并明确不做意识主张。

---

## Roadmap

- [ ] 让"心跳频率下的自我预测"真正可学（当前 `self_pred` 打不过常数基线，是本项目最大的已知失败）
- [ ] 工作空间槽位的内容演化可视化（把"念头"画成轨迹）
- [ ] 长时记忆的衰减与遗忘曲线（现在是环形缓冲，没有真正的遗忘）
- [ ] 从玩具世界扩展到真实视频/音频流
- [ ] 把 `runs/*.jsonl` 采样进仓库，让结果无本机也能复现

---

## 已知限制

- **心跳频率下的自我预测是失败的**（见上，这不是隐藏的 bug，是公开结论）；
- `voice/` 语音壳是演示用的，RVC 变声需要你自备模型，不随仓库分发；
- 工具层（联网搜索/抓取）默认关闭，且只读；
- 只覆盖两个"意识指标"（全局工作空间、自模型），其余不做声称；
- 没有多轮长期记忆，会话即记忆边界。

---

## 致谢

- Qwen2.5 团队（本地语言基座）
- llama.cpp / faster-whisper / edge-tts / bge 的作者们
- 所有把"意识"写成可测指标、并愿意公开失败结果的研究者

## 许可

MIT © 2026 krfenz。第三方依赖与它们的许可证见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

<details>
<summary><b>English TL;DR</b></summary>

**CIM (Conscious Integrated Machine)** is a 6.3M-parameter cognitive architecture experiment: a small brain that predicts itself, gets rewarded for becoming *predictable*, and learns online — no offline training set, no fine-tuning, no persona-prompt trick.

Four layers: RSSM world model (h=128, z=16×16 discrete) → multi-sensory encoder (vision/audio/proprio/lang, 4×256 tokens) → zero-parameter global workspace (K=7 competition, γ=0.9 decay, identity broadcast) → self-model with a causal separation gate. `pred_err` serves double duty: intrinsic reward (`-pred_err`) and surprise injection into the workspace (`α=0.1`).

It learns while running: 4240 ticks / 670 online updates / 0 rollbacks, reconstruction 0.0039 → 0.0017. The causal gate goes from 0.59 to 1.0 accuracy at telling "the world changed me" from "I changed myself".

**Published honestly**: the self-prediction head *loses* to a constant baseline (0.0414 vs 0.0145) — a structural finding at 10Hz, documented rather than hidden in [`docs/RESULTS.md`](docs/RESULTS.md).

Run it: `pip install -r requirements.txt && python -m pytest tests -q` (30 tests, ~5 s on CPU). A local Qwen2.5-3B GGUF is optional and only used as the "mouth".

Not a chatbot, not a claim of consciousness — an architecture you can run, measure, and argue with.

</details>

---

## 联系

- **邮箱**：3313033885@qq.com
- **Issue**：<https://github.com/krfenz/cim/issues>

想讨论架构、复现某个数字、或者指出我哪里错了，都欢迎直接发信。
如果你在自己的机器上跑出了不一样的结果，尤其欢迎 —— 这个项目最缺的就是别人手里的数字。