"""ChromaDB 持久化、幂等写入与余弦检索的集成测试。"""

from __future__ import annotations

from conftest import SAMPLE_DOCS, fake_embed, make_collection
from init_chroma import chunk_id


def test_collection_persists_to_directory(tmp_path):
    path = tmp_path / "chroma_data"
    coll = make_collection(path)
    assert coll.count() == 0

    coll.upsert(
        ids=["a"],
        documents=["低钠盐可以降低中风风险"],
        embeddings=[fake_embed("低钠盐可以降低中风风险")],
        metadatas=[{"source": "book/01-不要早死.md", "chunk_index": 0}],
    )
    assert coll.count() == 1
    assert (path / "chroma.sqlite3").exists() or any(path.iterdir())

    # 重新打开同一目录（模拟进程重启），数据仍在
    reopened = make_collection(path)
    assert reopened.count() == 1
    got = reopened.get(ids=["a"], include=["documents", "metadatas"])
    assert got["documents"] == ["低钠盐可以降低中风风险"]
    assert got["metadatas"][0]["source"] == "book/01-不要早死.md"


def test_upsert_with_stable_ids_is_idempotent(tmp_path):
    coll = make_collection(tmp_path / "chroma")
    ids = [chunk_id("book/05-不要浪费钱.md", i) for i in range(3)]
    docs = ["甲" * 10, "乙" * 10, "丙" * 10]
    metas = [{"source": "book/05-不要浪费钱.md", "chunk_index": i} for i in range(3)]

    for _ in range(3):
        coll.upsert(
            ids=ids,
            documents=docs,
            embeddings=[fake_embed(d) for d in docs],
            metadatas=metas,
        )

    assert coll.count() == 3
    assert len(set(ids)) == 3


def test_cosine_query_returns_relevant_source(collection):
    res = collection.query(
        query_embeddings=[fake_embed("低钠盐 中风 风险")],
        n_results=2,
        include=["documents", "metadatas", "distances"],
    )
    assert res["metadatas"][0][0]["source"] == "book/01-不要早死.md"
    distance = res["distances"][0][0]
    assert 0.0 <= distance <= 2.0


def test_metadata_roundtrip(collection):
    got = collection.get(where={"source": "book/15-租房与买房.md"}, include=["metadatas"])
    assert len(got["ids"]) == 1
    meta = got["metadatas"][0]
    assert meta["chunk_index"] == 0
    assert meta["total_chunks"] == 1


def test_upsert_updates_changed_chunk(tmp_path):
    coll = make_collection(tmp_path / "chroma")
    cid = chunk_id("book/24-看病.md", 0)

    coll.upsert(
        ids=[cid],
        documents=["旧内容"],
        embeddings=[fake_embed("旧内容")],
        metadatas=[{"source": "book/24-看病.md", "chunk_index": 0}],
    )
    coll.upsert(
        ids=[cid],
        documents=["新内容"],
        embeddings=[fake_embed("新内容")],
        metadatas=[{"source": "book/24-看病.md", "chunk_index": 0}],
    )

    assert coll.count() == 1
    assert coll.get(ids=[cid], include=["documents"])["documents"] == ["新内容"]


def test_directory_contains_database_files(tmp_path):
    """chroma_data/ 目录本身就是数据库：持久化文件都落在里面。"""
    path = tmp_path / "chroma"
    coll = make_collection(path)
    coll.upsert(
        ids=["x"],
        documents=["知识库内容"],
        embeddings=[fake_embed("知识库内容")],
        metadatas=[{"source": "book/01-不要早死.md", "chunk_index": 0}],
    )

    files = [p for p in path.rglob("*") if p.is_file()]
    assert files, "chroma_data/ 下应生成持久化文件"
    assert any(p.name.endswith(".sqlite3") or p.suffix == ".bin" for p in files)


def test_sample_docs_are_distinct(collection):
    assert collection.count() == len(SAMPLE_DOCS)
