"""pytest 配置：把 CIM 根加入 sys.path，使 `import cim` 可用。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
