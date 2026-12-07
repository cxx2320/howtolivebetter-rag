"""FastAPI 接口测试（用假 Ollama，不需要真实模型）。"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

import config
import web_app
from conftest import fake_embed, make_collection


class FakeOllama:
    def __init__(self, answer: str = "低钠盐能降低中风风险。", error: Exception | None = None):
        self.answer = answer
        self.error = error
        self.prompts: list[str] = []

    def generate(self, model, prompt, options=None):
        assert model == config.GEN_MODEL
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return {"response": self.answer}


@pytest.fixture()
def client(collection, monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(web_app, "get_collection", lambda: collection)
    monkeypatch.setattr(web_app, "embed_query", lambda q: fake_embed(q))
    monkeypatch.setattr(web_app, "_gen_client", lambda: fake)
    with TestClient(web_app.app) as c:
        c.fake_ollama = fake
        yield c


def test_ask_returns_answer_and_sources(client):
    resp = client.post("/api/ask", json={"question": "低钠盐能降低中风风险吗？"})
    assert resp.status_code == 200

    data = resp.json()
    assert data["answer"] == "低钠盐能降低中风风险。"
    assert data["elapsed_ms"] >= 0
    assert len(data["sources"]) == 4
    top = data["sources"][0]
    assert top["file"] == "book/01-不要早死.md"
    assert isinstance(top["distance"], float)
    assert 0.0 <= top["distance"] <= 2.0
    assert len(top["snippet"]) <= 200


def test_prompt_contains_context_and_rules(client):
    client.post("/api/ask", json={"question": "替人担保有什么风险？"})
    prompt = client.fake_ollama.prompts[-1]
    assert "[片段1]" in prompt
    assert "替别人担保" in prompt  # 检索到的知识库内容
    assert "不要编造" in prompt
    assert "替人担保有什么风险？" in prompt


def test_empty_question_rejected(client):
    assert client.post("/api/ask", json={"question": "   "}).status_code == 400
    assert client.post("/api/ask", json={"question": ""}).status_code == 400


def test_too_long_question_rejected(client):
    resp = client.post("/api/ask", json={"question": "病" * 2001})
    assert resp.status_code == 400


def test_empty_knowledge_base_returns_503(tmp_path, monkeypatch):
    empty = make_collection(tmp_path / "empty")
    monkeypatch.setattr(web_app, "get_collection", lambda: empty)
    client = TestClient(web_app.app)
    resp = client.post("/api/ask", json={"question": "低钠盐有用吗"})
    assert resp.status_code == 503
    assert "init_chroma.py" in resp.json()["detail"]


def test_retrieval_error_returns_502(monkeypatch):
    def boom():
        raise RuntimeError("chroma 打不开")

    monkeypatch.setattr(web_app, "get_collection", boom)
    client = TestClient(web_app.app)
    resp = client.post("/api/ask", json={"question": "低钠盐有用吗"})
    assert resp.status_code == 502
    assert "检索失败" in resp.json()["detail"]


def test_generation_error_returns_502(collection, monkeypatch):
    monkeypatch.setattr(web_app, "get_collection", lambda: collection)
    monkeypatch.setattr(web_app, "embed_query", lambda q: fake_embed(q))
    monkeypatch.setattr(web_app, "_gen_client", lambda: FakeOllama(error=RuntimeError("ollama 掉了")))

    client = TestClient(web_app.app)
    resp = client.post("/api/ask", json={"question": "低钠盐有用吗"})
    assert resp.status_code == 502
    assert "生成失败" in resp.json()["detail"]


def test_health_ok(client):
    data = client.get("/api/health").json()
    assert data["status"] == "ok"
    assert data["count"] == 4
    assert data["collection"] == config.COLLECTION_NAME
    assert data["embed_model"] == config.EMBED_MODEL


def test_health_empty(tmp_path, monkeypatch):
    empty = make_collection(tmp_path / "empty")
    monkeypatch.setattr(web_app, "get_collection", lambda: empty)
    data = TestClient(web_app.app).get("/api/health").json()
    assert data["status"] == "empty"
    assert data["count"] == 0


def test_index_page_served(client):
    resp = client.get("/")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/html")
    body = resp.text
    assert "健康问答" in body
    assert "/api/ask" in body
    assert "参考来源" in body


def test_build_prompt_without_context():
    prompt = web_app.build_prompt("问题", [])
    assert "（未检索到相关内容）" in prompt


def test_sources_are_truncated(collection, monkeypatch):
    monkeypatch.setattr(web_app, "get_collection", lambda: collection)
    monkeypatch.setattr(web_app, "embed_query", lambda q: fake_embed(q))
    monkeypatch.setattr(web_app, "_gen_client", lambda: FakeOllama())
    data = TestClient(web_app.app).post("/api/ask", json={"question": "担保"}).json()
    assert all(len(s["snippet"]) <= 200 for s in data["sources"])
