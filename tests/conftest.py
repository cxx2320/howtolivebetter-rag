"""测试共用夹具：不依赖 Ollama，用确定性的假嵌入验证整条链路。"""

from __future__ import annotations

import zlib

import chromadb
import pytest

import config

DIM = 64


@pytest.fixture(autouse=True)
def _isolate_llm_backend(monkeypatch):
    """本地 .env 可能开了 deepseek 模式；测试默认固定在 ollama，避免依赖网络。"""
    monkeypatch.setattr(config, "LLM_BACKEND", "ollama")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")

SAMPLE_DOCS = [
    (
        "book/01-不要早死.md",
        "低钠盐通过减少钠摄入来帮助控制血压，长期来看可以降低中风和心血管事件的风险。"
        "但肾功能不全的人排出钾的能力下降，吃低钠盐前应先问医生。",
    ),
    (
        "book/08-别把自己搭进去.md",
        "替别人担保意味着对方不还钱时，债主可以直接找你。签字之前先想清楚最坏的结果，"
        "以及自己能不能承受这笔钱彻底收不回来。",
    ),
    (
        "book/15-租房与买房.md",
        "租房签合同前要看清押金退还条款，退租时把水电读数、墙面和家具状态拍照留档，"
        "避免房东以各种理由扣押金。",
    ),
    (
        "book/24-看病.md",
        "去医院前先整理好自己的症状时间线、正在吃的药和既往检查报告，"
        "这样医生问诊时你能用最少的时间说清最关键的信息。",
    ),
]


def fake_embed(text: str, dim: int = DIM) -> list[float]:
    """字符 bigram 哈希到固定维度，余弦相似度足以区分主题。"""
    vec = [0.0] * dim
    normalized = "".join(text.lower().split())
    if not normalized:
        return vec
    for i in range(len(normalized)):
        bigram = normalized[i : i + 2]
        vec[zlib.crc32(bigram.encode("utf-8")) % dim] += 1.0
    norm = sum(v * v for v in vec) ** 0.5
    return [v / norm for v in vec] if norm else vec


def make_collection(path) -> chromadb.api.models.Collection.Collection:
    client = chromadb.PersistentClient(
        path=str(path),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name="howtolivebetter",
        embedding_function=None,
        configuration={"hnsw": {"space": "cosine"}},
    )


@pytest.fixture()
def collection(tmp_path):
    coll = make_collection(tmp_path / "chroma")
    coll.upsert(
        ids=[f"id-{i}" for i in range(len(SAMPLE_DOCS))],
        documents=[doc for _, doc in SAMPLE_DOCS],
        embeddings=[fake_embed(doc) for _, doc in SAMPLE_DOCS],
        metadatas=[
            {"source": src, "chunk_index": 0, "total_chunks": 1}
            for src, _ in SAMPLE_DOCS
        ],
    )
    return coll
