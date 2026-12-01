# AGENTS.md — 本项目的工程约定

> 给人类协作者与 AI 助手看：动手前先读这份。
> 与其它文档冲突时，以 **§1 硬约束** 为准。

## 0. 项目定位

- **CIM = Conscious Integrated Machine**：有自我意识雏形、能在运行中学习的小心智。
  **不是**虚拟主播，**不是** chatbot 套壳。
- **不训练**：没有离线训练阶段。学习只发生在 `voice/mind/mind.py` 的**在线迭代学习**里；
  语言表达由本地 Qwen 渲染，CIM 负责内容与意图。
- 一切设计服务于**可测量**：新增机制应当能被 `scripts/probe.py` 或 `tests/` 观测到。

## 1. 硬约束（强制）

1. **不引入离线训练管线**。任何"先预训练再推理"的改动都偏离项目目标，请先开 issue 讨论。
2. **L3 全局工作空间保持零可训参数**（K=7 竞争 + γ=0.9 衰减 + 恒等广播是硬规则）。
   这是本项目的核心假设：什么进入意识，应由规则决定而非梯度决定。
3. **资源节制**：默认档 6.3M 参数 / 731MB 峰值显存；测试必须在纯 CPU 上跑通（CI 就是这么跑的）。
   重任务不并行；长任务落 checkpoint，可中断。
4. **改动后同步文档**：代码 / 配置 / 实验产出的变更，同步更新本文件与 `docs/DEVLOG.md`
   （现状、命令、未完成项），保持文档与代码一致。
5. **不提交**：`.cache/`、模型权重（`models/*.gguf`）、`runs/*.jsonl`、任何密钥或个人路径。

## 2. 自检 / 常用命令

```bash
python -m pytest tests -q             # 30 个测试：形状 / K 容量 / 闭环 / 学习模式
python scripts/smoke.py               # 冒烟：随机数据 forward/backward 不崩
python scripts/verify_env.py          # 环境自检：torch/CUDA/显存/bf16
python scripts/probe.py --config configs/tiny.yaml   # 行为指标探针
python scripts/probe.py --mind        # 随机初值 vs 在线学习后
python scripts/mind_learn.py --rounds 40             # 在线学习，落 runs/mind_learn.jsonl
python scripts/ablation.py --steps 2  # 消融台（遍历 learning.* 档）
python scripts/voice_smoke.py --voice --mind --rvc    # 语音壳冒烟（需额外依赖）
```

语音壳（可选）：`voice/llm_server.py`（本地 Qwen 服务）→ `voice/voice_test.py`（麦克风问答）→
`voice/control.py`（可视化总控）。

## 3. 编码约定

- 行为 / 超参尽量做成**声明式数据**：超参集中在 `cim/config.py` 的 dataclass 与 `configs/*.yaml`，
  **不散落魔法数**；设计核心（`K=7` / `γ=0.9` / `free_bits=1.0`）不要擅自改。
- "怎么学"与"学什么"分离：可换机制放 `cim/learning/`，通过 `config.learning.<layer>.mode` 切换。
- 关键处用中文注释 / docstring；不新增无谓文件。
- 固定随机种子（`train.seed`），保证可复现。
- **目录即模块**：根目录**不放**独立 `.py`；入口在各模块内。每个模块文件夹内放一个
  **文件名即说明**的 `*.txt`（描述该模块组成与功能）。
- 新增机制必须配测试；能用 `probe.py` 量化的，要给数字。

## 4. 现状

当前状态、验证数字与失败项见 [`docs/RESULTS.md`](docs/RESULTS.md)；
每个里程碑"为什么这么改"见 [`docs/DEVLOG.md`](docs/DEVLOG.md)。

一句话：四层闭环可跑、30 测试全绿、在线学习有效（因果门 0.59→1.0）、
**自预测仍打不过常数基线**（已知失败，见 RESULTS）。