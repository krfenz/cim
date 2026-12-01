# 参与贡献

这是一个小型研究性项目，欢迎三类贡献：

1. **修复本文档公开的失败项** —— 目前 `self_pred` 打不过常数基线（见 [docs/RESULTS.md](docs/RESULTS.md)）；
2. **增加新的可测量机制** —— 任何新想法都应该能被 `scripts/probe.py` 量化；
3. **文档与可复现性** —— 让下一个人能 5 分钟内跑起来。

## 开发流程

```bash
git clone https://github.com/krfenz/cim.git && cd cim
python -m venv .venv && . .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

python -m pytest tests -q    # 必须全绿
python scripts/smoke.py
```

## 提交前自查

- [ ] `python -m pytest tests -q` 全绿（必须能在纯 CPU 上跑通）
- [ ] `python -m compileall -q cim voice scripts tests` 无输出
- [ ] 新增机制有测试，且（如果可量化）给出 `probe.py` 的数字
- [ ] 没有提交 `.cache/`、`models/*.gguf`、`runs/*.jsonl`、密钥、个人绝对路径
- [ ] 如果改了行为，同步更新 `docs/RESULTS.md` 与 `docs/DEVLOG.md`

## 代码风格

- 超参写进 `configs/*.yaml` 或 `cim/config.py` 的 dataclass，不要散落魔法数；
- 设计核心（`K=7` / `γ=0.9` / `free_bits=1.0` / L3 零参数）属于项目假设，改动请先开 issue 讨论；
- 中文注释与 docstring 是项目惯例，欢迎保持；
- 固定随机种子，结果要可复现。

## 关于"意识"

本项目**不做意识主张**。我们只实现并测量若干"意识指标"（全局工作空间、自模型、元认知），
请把讨论放在"这个机制可测吗"的层面，而不是"它有没有意识"。

## 报告问题

开 issue 时请附：操作系统、Python/PyTorch 版本、`python scripts/verify_env.py` 输出、
完整报错。涉及数字的，请说明 `configs/` 用的是哪一档。