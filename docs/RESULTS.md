# 实测结果（含失败项）

本文件是 README 里数字的完整出处。所有数字都能在 `runs/` 里找到对应 JSON，
或用下面命令在本机重跑出来。

复现环境：Python 3.12 · PyTorch 2.14.0 (CUDA) · 消费级 8GB 笔记本显卡 ·
`configs/default.yaml`（6.30M 参数，单 batch 峰值显存 731MB）。

```bash
python -m pytest tests -q                     # 30 passed
python scripts/probe.py --config configs/tiny.yaml
python scripts/probe.py --mind                # 随机初值 vs 在线学习后
python scripts/mind_learn.py --rounds 40      # 4240 tick 在线学习
```

---

## 1. 测试

```
$ python -m pytest tests -q
30 passed in 5.09s
```

覆盖：张量形状、K=7 容量上限、四层闭环、学习模式切换、因果门、快照、记忆检索、
工具层权限与路径沙箱、语言渲染模式。

## 2. 行为指标探针（`runs/probe.json`）

| 指标 | 阈值 | 实测 | 结论 |
| --- | --- | --- | --- |
| `k_capacity` | K=7 全部进入 | 7 | ✅ |
| `surprise_corr` | 预测误差与显著性正相关 | **0.8802** | ✅ |
| `cf_pairwise` | 反事实头区分动作 | **0.634** | ✅ |
| `slot_cosine` | 槽位时序自洽 | **0.9873** | ✅ |
| `self_pred_mse` vs `constant_baseline` | 优于常数基线 | **0.0414 vs 0.0145** | ❌ |

### 关于 `self_pred_mse` 的失败

`mean, pred, next = forward(t)` 之后：

$$
\text{self\_pred\_mse} = \mathrm{MSE}\big(\text{next}.\text{h\_self},\ \text{pred}.\text{h\_self}\big)
$$

在同一段轨迹上，**常数基线**取 `h_self` 的轨迹均值，`MSE = 0.0145`；
模型的自预测是 `0.0414`，**比"永远猜平均值"还差近 3 倍**。

这不是欠训练：`scripts/probe.py --mind` 训练 800 步之后，自预测从 `0.0189` 降到 `0.0128`，
而基线同时从 `0.0076` 变到 `0.0087` —— 差距没有缩小。

结构性原因：10Hz 心跳意味着相邻 tick 的 `h_self` 几乎相同（时序余弦 0.9974）。
在这种情况下，"预测下一步"的方差极小，任何带噪声的小网络都不如直接输出均值。
**换句话说：心跳频率下，自我预测几乎没有可学的东西。**

修复方向（未做）：提高心跳频率让状态动态化、改为预测约 1 秒后的状态、或把自预测目标
从 `h_self` 换成"意图 / 不确定性"这类更慢的变量。

## 3. 随机初值 vs 在线学习（`runs/probe_mind.json`）

| 指标 | 随机初值 | 在线学习后 | 结论 |
| --- | --- | --- | --- |
| `source_separation` | 0.0047 | **0.9006** | ✅ 学会区分"谁说的" |
| `gate_acc`（因果门准确率） | 0.5938 | **1.0** | ✅ 学会区分"谁造成的" |
| `self_identity`（h_self 时序余弦） | 0.9994 | 0.9974 | 一致性保持 |
| `self_pred_mse` | 0.0189 | 0.0128 | ❌ 仍差于基线 |

`source_separation` 与 `gate_acc` 是本项目最硬的一组证据：
L4 的因果分离门在只依赖在线学习的情况下，从"接近瞎猜"变成"完全正确"。

## 4. 在线学习曲线（`runs/mind_learn.json`）

```
rounds = 40
ticks = 4240
updates = 670          # 每 8 个 tick 更新一次
rollbacks = 0          # 更新后损失变差者被自动还原——一次都没有触发
recon      0.0039 → 0.0017
pred_err   0.0118 → 0.0107
reward     0.0020 → 0.0011
loss      16.4193 → 16.4099
```

### 为什么总损失几乎不动

`loss = recon + free_bits·KL + …`，而 `free_bits=1.0` 把 KL 压到 ≈16 的地板。
所以总损失天然在 16.4 附近震荡，**看总损失什么都看不出来**，必须看 `recon`。

这是 free-bits 设计的代价，也是它的价值：随机状态 `z` 不会被 KL 项逼成恒等噪声，
同时它的信息量被显式限制在"重构所必需"的水平。

原始轨迹已采样到 [`docs/assets/mind_learn_trace.jsonl`](assets/mind_learn_trace.jsonl)（4240 条），
README 的学习曲线图由它绘制，可离线复现。

## 5. 规模

| 配置 | 参数量 | 峰值显存 |
| --- | --- | --- |
| `configs/tiny.yaml` | 215,596 | < 100MB |
| `configs/default.yaml` | 6,300,000 左右 | 731MB |

各层参数分布（default）：L1 世界模型约占七成，L2 编码器约两成，
L4 自模型极小，**L3 全局工作空间 = 0 个可训参数**。