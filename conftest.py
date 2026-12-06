"""pytest 引导：确保从仓库根目录直接运行 pytest 时可导入 ``src`` 布局的包。

官方文档命令使用 ``PYTHONPATH=src`` 运行 unittest；此引导让
``python -m pytest tests`` 在未安装包、未设置 PYTHONPATH 的环境下同样可用。
"""

from __future__ import annotations

import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
