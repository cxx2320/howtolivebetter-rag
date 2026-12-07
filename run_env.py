"""运行环境辅助。

问题背景：机器上可能还装着另一份全局 Python，它的 chromadb 依赖（尤其是
opentelemetry）可能是坏的。项目依赖装在自带的 `.venv` 里，所以当有人直接
用 `python init_chroma.py` / `python web_app.py` 启动时，这里会自动切换到
项目的 `.venv`，避免莫名其妙的 ImportError。
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

_VENV_PYTHONS = (
    PROJECT_ROOT / ".venv" / "Scripts" / "python.exe",  # Windows
    PROJECT_ROOT / ".venv" / "bin" / "python",  # macOS / Linux
)


def ensure_venv() -> None:
    """当前解释器不是项目 .venv 时，用它重新执行当前脚本。"""
    venv_python = next((p for p in _VENV_PYTHONS if p.exists()), None)
    if venv_python is None:
        return

    try:
        if Path(sys.executable).resolve() == venv_python.resolve():
            return
    except OSError:  # pragma: no cover - 极少数路径异常
        return

    print(f"[INFO] 检测到项目虚拟环境，自动切换解释器：{venv_python}", flush=True)
    sys.stdout.flush()
    sys.stderr.flush()
    os.execv(str(venv_python), [str(venv_python), *sys.argv])
