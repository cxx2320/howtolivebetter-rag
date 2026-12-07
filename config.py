"""集中配置。

默认值与《需求文档》v2.0 一致；需要改端口、换模型、挪数据目录时，
优先用环境变量覆盖，而不是改代码。

本地密钥等私有配置写在同目录的 `.env`（已加入 .gitignore），格式为 KEY=VALUE。
真实环境变量优先于 `.env`，方便临时覆盖。
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def _load_dotenv(path: Path) -> None:
    """极简 .env 读取：支持 # 注释、export 前缀、成对引号。"""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        if key.startswith("export "):
            key = key[len("export ") :].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        os.environ.setdefault(key, value)


_load_dotenv(BASE_DIR / ".env")


def _path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if not raw:
        return default
    return Path(raw).expanduser().resolve()


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"环境变量 {name}={raw!r} 不是合法整数") from None


# ------------------------- 知识库 -------------------------
REPO_URL = os.getenv("HLB_REPO_URL", "https://github.com/eternity4719/HowToLiveBetter.git")
WORK_DIR = _path("HLB_WORK_DIR", BASE_DIR / "howtolivebetter_data")
BOOK_DIR = WORK_DIR / "book"

# ------------------------- 向量库 -------------------------
# chroma_data/ 目录就是数据库本体，备份/迁移复制它即可。
CHROMA_DIR = _path("HLB_CHROMA_DIR", BASE_DIR / "chroma_data")
COLLECTION_NAME = os.getenv("HLB_COLLECTION", "howtolivebetter")

# ------------------------- 模型 -------------------------
EMBED_MODEL = os.getenv("HLB_EMBED_MODEL", "bge-m3")
GEN_MODEL = os.getenv("HLB_GEN_MODEL", "qwen2.5:7b")
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
EMBED_TIMEOUT = _int("HLB_EMBED_TIMEOUT", 120)  # 秒
GEN_TIMEOUT = _int("HLB_GEN_TIMEOUT", 300)  # 秒

# ------------------------- 生成后端 -------------------------
# ollama：本地 qwen2.5（需求文档默认，全离线）
# deepseek：DeepSeek API（质量更高，需要网络和 API Key）
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "").strip()
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com").rstrip("/")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
DEEPSEEK_TIMEOUT = _int("HLB_DEEPSEEK_TIMEOUT", 120)

_backend = os.getenv("HLB_LLM_BACKEND", "").strip().lower()
# 没显式指定后端时：配了 Key 就走 DeepSeek，否则沿用本地 Ollama
LLM_BACKEND = _backend or ("deepseek" if DEEPSEEK_API_KEY else "ollama")
if LLM_BACKEND not in ("ollama", "deepseek"):
    raise SystemExit(f"HLB_LLM_BACKEND={LLM_BACKEND!r} 无效，可选 ollama / deepseek")

# 当前实际使用的生成模型名（用于页面展示与 /api/health）
def active_gen_model() -> str:
    return DEEPSEEK_MODEL if LLM_BACKEND == "deepseek" else GEN_MODEL


ACTIVE_GEN_MODEL = active_gen_model()

# ------------------------- 切块与检索 -------------------------
CHUNK_SIZE = _int("HLB_CHUNK_SIZE", 1200)
CHUNK_OVERLAP = _int("HLB_CHUNK_OVERLAP", 150)
BATCH_SIZE = _int("HLB_BATCH_SIZE", 8)
TOP_K = _int("HLB_TOP_K", 5)

# ------------------------- Web -------------------------
WEB_HOST = os.getenv("HLB_HOST", "127.0.0.1")
WEB_PORT = _int("HLB_PORT", 8000)
