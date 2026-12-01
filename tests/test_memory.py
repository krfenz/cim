"""记忆库 + 渲染脚手架 单测。"""
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _tmp():
    return os.path.join(ROOT, "runs", "_mem_test.jsonl")


def test_memory_add_search_persist():
    from voice.memory import MemoryStore

    p = _tmp()
    if os.path.exists(p):
        os.remove(p)
    m = MemoryStore(p)
    assert len(m) == 0
    m.add("我喜欢爬山", bge=np.array([1.0, 0.0]), cim=np.array([1.0, 0.0]), role="world")
    m.add("股票市场大跌", bge=np.array([0.0, 1.0]), cim=np.array([0.0, 1.0]), role="world")
    hits = m.search(np.array([1.0, 0.1]), k=1)
    assert hits and "爬山" in hits[0]["text"]

    m2 = MemoryStore(p)                       # 重新加载
    assert len(m2) == 2
    assert m2.search(np.array([0.0, 1.0]), k=1)[0]["text"] == "股票市场大跌"
    os.remove(p)


def test_build_scaffold():
    from voice.app.loop import build_scaffold

    s = build_scaffold("你好", "【CIM内部快照】\n- 预测误差 pred_err: 低（0.01）",
                       [{"text": "我们聊过爬山", "score": 0.9, "role": "world"}],
                       commonsense="北京是中国的首都")
    assert "你好" in s and "爬山" in s and "北京" in s and "CIM内部快照" in s

    s2 = build_scaffold("嗯", "", [])
    assert "CIM" in s2 and "嗯" in s2
