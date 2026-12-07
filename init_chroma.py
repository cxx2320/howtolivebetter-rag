#!/usr/bin/env python3
"""HowToLiveBetter → ChromaDB 知识库初始化。

用法:
    python init_chroma.py

前置:
    - Ollama 运行中，且已 ollama pull bge-m3
    - pip install -r requirements.txt

脚本做四件事:
    1. 克隆/复用 HowToLiveBetter 仓库的 book/*.md
    2. 按字符数切块（默认 1200 / 150 overlap，优先在段落边界断开）
    3. 调用 Ollama bge-m3 批量生成嵌入
    4. 用 md5(相对路径::块序号) 作为稳定 ID，upsert 进 ChromaDB

重复运行是幂等的：同一个文件同一块永远得到同一个 ID，不会产生重复数据。
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __name__ == "__main__":
    from run_env import ensure_venv

    ensure_venv()

try:
    import chromadb
    import ollama
except ImportError as exc:  # 全局 Python 的 chromadb 依赖可能已损坏
    sys.exit(
        f"[ERROR] 依赖导入失败: {exc}\n"
        "        请使用项目虚拟环境安装并运行：\n"
        r"        .\.venv\Scripts\python.exe -m pip install -r requirements.txt" "\n"
        r"        .\.venv\Scripts\python.exe init_chroma.py"
    )

import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def make_client(timeout: int = config.EMBED_TIMEOUT) -> "ollama.Client":
    """带超时的 Ollama 客户端；连不上时不会无限挂起。"""
    return ollama.Client(host=config.OLLAMA_HOST, timeout=timeout)


def _as_dict(resp) -> dict:
    if isinstance(resp, dict):
        return resp
    for attr in ("model_dump", "dict"):
        fn = getattr(resp, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # pragma: no cover - 兼容不同 pydantic 版本
                pass
    return {k: getattr(resp, k) for k in dir(resp) if not k.startswith("_")}


def model_names(client: "ollama.Client") -> list[str]:
    """列出本地模型名，兼容 ollama-python 新旧返回结构。"""
    data = _as_dict(client.list())
    names: list[str] = []
    for item in data.get("models") or []:
        item = _as_dict(item)
        name = item.get("model") or item.get("name")
        if name:
            names.append(str(name))
    return names


def check_ollama() -> None:
    client = make_client()
    try:
        names = model_names(client)
    except Exception as exc:  # noqa: BLE001 - 需要把底层错误原样告诉用户
        sys.exit(
            "[ERROR] 无法连接 Ollama "
            f"({config.OLLAMA_HOST}): {exc}\n"
            "        请确认 Ollama 已启动（Windows/macOS 通常开机自启，Linux 执行 ollama serve）"
        )

    if not any(n == config.EMBED_MODEL or n.split(":")[0] == config.EMBED_MODEL for n in names):
        sys.exit(
            f"[ERROR] 未找到嵌入模型 {config.EMBED_MODEL}，请执行: ollama pull {config.EMBED_MODEL}\n"
            f"        当前已有模型: {', '.join(names) or '（无）'}"
        )
    print(f"[OK] Ollama 可用，{config.EMBED_MODEL} 已就绪")


def clone_repo() -> list[Path]:
    if config.BOOK_DIR.exists():
        files = sorted(config.BOOK_DIR.glob("*.md"))
        if files:
            print(f"[OK] 知识库已存在: {config.BOOK_DIR}（{len(files)} 个 Markdown 文件）")
            return files

    if config.WORK_DIR.exists():
        shutil.rmtree(config.WORK_DIR)
    print("[INFO] 克隆 HowToLiveBetter ...")
    try:
        subprocess.run(
            ["git", "clone", "--depth", "1", config.REPO_URL, str(config.WORK_DIR)],
            check=True,
        )
    except FileNotFoundError:
        sys.exit("[ERROR] 未找到 git 命令，请先安装 Git 并加入 PATH")
    except subprocess.CalledProcessError as exc:
        sys.exit(f"[ERROR] git clone 失败（exit={exc.returncode}），请检查网络或代理设置")

    files = sorted(config.BOOK_DIR.glob("*.md"))
    if not files:
        sys.exit(f"[ERROR] {config.BOOK_DIR} 下没有 .md 文件，仓库结构可能与预期不符")
    print(f"[OK] 获取 {len(files)} 个 Markdown 文件")
    return files


def split_text(text: str, size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP):
    """按字符切块，尽量在段落边界断开。

    - size 必须为正，overlap 必须小于 size，否则会死循环或重复切同一段。
    - 块内容会 strip()，空白块直接丢弃。
    """
    if size <= 0:
        raise ValueError("size 必须为正整数")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap 必须满足 0 <= overlap < size")

    chunks: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        if end < n:
            window = text[start:end]
            # 在 end 附近找最后一个换行，避免把段落切断
            pos = window.rfind("\n")
            if pos > size * 0.6:
                end = start + pos + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= n:
            break
        start = max(start + 1, end - overlap)  # 兜底：保证一定会前进
    return chunks


def chunk_id(rel_path: str, index: int) -> str:
    return hashlib.md5(f"{rel_path}::{index}".encode("utf-8")).hexdigest()


def embed_texts(texts: list[str], client: "ollama.Client | None" = None, attempts: int = 3) -> list[list[float]]:
    """批量调用 Ollama bge-m3，失败自动重试。"""
    client = client or make_client()
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), config.BATCH_SIZE):
        batch = texts[i : i + config.BATCH_SIZE]
        last_error: Exception | None = None
        for attempt in range(1, attempts + 1):
            try:
                resp = client.embed(model=config.EMBED_MODEL, input=batch)
                embeddings.extend(_as_dict(resp)["embeddings"])
                break
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                if attempt < attempts:
                    time.sleep(attempt)
        else:
            raise RuntimeError(f"生成嵌入失败（已重试 {attempts} 次）: {last_error}")
    if len(embeddings) != len(texts):
        raise RuntimeError(f"嵌入数量不匹配：期望 {len(texts)}，实际 {len(embeddings)}")
    return embeddings


def open_collection():
    config.CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    try:
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=None,  # 向量由本脚本手动传入
            configuration={"hnsw": {"space": "cosine"}},
        )
    except TypeError:  # 旧版 chromadb 没有 configuration 参数
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )


def main() -> int:
    print("=" * 60)
    print("HowToLiveBetter → ChromaDB 初始化")
    print("=" * 60)

    started = time.time()
    check_ollama()
    md_files = clone_repo()

    collection = open_collection()
    print(f"[OK] ChromaDB 已就绪，集合: {config.COLLECTION_NAME}，当前条数: {collection.count()}")

    client = make_client()
    total_chunks = 0
    for idx, md_file in enumerate(md_files, 1):
        rel_path = f"book/{md_file.name}"
        text = md_file.read_text(encoding="utf-8")
        chunks = split_text(text)
        if not chunks:
            print(f"  [{idx}/{len(md_files)}] {md_file.name}  →  空文件，跳过")
            continue

        ids = [chunk_id(rel_path, i) for i in range(len(chunks))]
        metadatas = [
            {"source": rel_path, "chunk_index": i, "total_chunks": len(chunks)}
            for i in range(len(chunks))
        ]

        embeddings = embed_texts(chunks, client=client)
        collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total_chunks += len(chunks)
        print(f"  [{idx}/{len(md_files)}] {md_file.name}  →  {len(chunks)} chunks")

    print(f"\n[完成] 本次写入 {total_chunks} 个 chunk，共 {collection.count()} 条；"
          f"持久化目录: {config.CHROMA_DIR}")
    print(f"[耗时] {time.time() - started:.1f}s")

    verify(collection, client)
    return 0


def verify(collection, client: "ollama.Client") -> None:
    """入库后做一次检索自检，距离越小越相关。"""
    if collection.count() == 0:
        print("[WARN] 集合为空，跳过检索验证")
        return
    test_q = "低钠盐 降低 中风 风险"
    try:
        q_emb = _as_dict(client.embed(model=config.EMBED_MODEL, input=[test_q]))["embeddings"][0]
        res = collection.query(query_embeddings=[q_emb], n_results=min(3, collection.count()))
    except Exception as exc:  # noqa: BLE001
        print(f"[WARN] 检索验证失败: {exc}")
        return

    print("\n[验证] 检索测试:")
    for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
        snippet = doc.replace("\n", " ")[:60]
        print(f"  - {meta['source']}  (cosine_distance={dist:.4f})  {snippet}...")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n[中断] 已取消，已写入的数据仍然保留（upsert 幂等，可重新运行）")
        sys.exit(130)
