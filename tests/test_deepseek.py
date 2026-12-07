"""DeepSeek 生成后端测试：用 httpx.MockTransport，不访问真实网络。"""

from __future__ import annotations

import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient

import config
import web_app
from conftest import fake_embed, make_collection


def _client(handler) -> httpx.Client:
    return httpx.Client(
        base_url="https://api.deepseek.com",
        transport=httpx.MockTransport(handler),
    )


def _ok(content: str = "DeepSeek 回答") -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_generate_sends_expected_request(monkeypatch):
    seen: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.content)
        return _ok("  依据片段1，低钠盐有帮助。  ")

    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(config, "DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setattr(web_app, "_deepseek_client", lambda: _client(handler))

    items = [
        {"source": "book/01-不要早死.md", "chunk_index": 0, "content": "低钠盐内容", "distance": 0.1}
    ]
    answer = web_app.generate_answer("低钠盐有用吗", items)

    assert answer == "依据片段1，低钠盐有帮助。"
    assert seen["url"] == "https://api.deepseek.com/chat/completions"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["body"]["model"] == "deepseek-chat"
    assert seen["body"]["stream"] is False
    prompt = seen["body"]["messages"][0]["content"]
    assert "低钠盐内容" in prompt
    assert "低钠盐有用吗" in prompt


def test_missing_api_key_raises(monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")

    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        web_app.generate_answer("问题", [])


def test_api_error_status_raises(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": {"message": "Authentication Fails"}})

    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-bad")
    monkeypatch.setattr(web_app, "_deepseek_client", lambda: _client(handler))

    with pytest.raises(RuntimeError, match="401"):
        web_app.generate_answer("问题", [])


def test_malformed_response_raises(monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"unexpected": True})

    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(web_app, "_deepseek_client", lambda: _client(handler))

    with pytest.raises(RuntimeError, match="格式异常"):
        web_app.generate_answer("问题", [])


def test_ask_endpoint_uses_deepseek(collection, monkeypatch):
    def handler(request: httpx.Request) -> httpx.Response:
        return _ok("低钠盐可以降低中风风险。")

    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-test")
    monkeypatch.setattr(web_app, "_deepseek_client", lambda: _client(handler))
    monkeypatch.setattr(web_app, "get_collection", lambda: collection)
    monkeypatch.setattr(web_app, "embed_query", lambda q: fake_embed(q))

    resp = TestClient(web_app.app).post("/api/ask", json={"question": "低钠盐有用吗"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == "低钠盐可以降低中风风险。"


def test_ask_endpoint_reports_missing_key(collection, monkeypatch):
    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "")
    monkeypatch.setattr(web_app, "get_collection", lambda: collection)
    monkeypatch.setattr(web_app, "embed_query", lambda q: fake_embed(q))

    resp = TestClient(web_app.app).post("/api/ask", json={"question": "低钠盐有用吗"})
    assert resp.status_code == 502
    assert "DEEPSEEK_API_KEY" in resp.json()["detail"]


def test_health_reports_deepseek_backend(tmp_path, monkeypatch):
    empty = make_collection(tmp_path / "chroma")
    monkeypatch.setattr(web_app, "get_collection", lambda: empty)
    monkeypatch.setattr(config, "LLM_BACKEND", "deepseek")
    monkeypatch.setattr(config, "DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setattr(config, "DEEPSEEK_API_KEY", "sk-test")

    data = TestClient(web_app.app).get("/api/health").json()
    assert data["llm_backend"] == "deepseek"
    assert data["gen_model"] == "deepseek-chat"
    assert data["key_configured"] is True


def test_dotenv_loader(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text(
        '# 注释\nDEEPSEEK_API_KEY="sk-from-file"\nexport HLB_PORT=9001\n',
        encoding="utf-8",
    )
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    monkeypatch.delenv("HLB_PORT", raising=False)

    config._load_dotenv(env_file)

    assert os.environ["DEEPSEEK_API_KEY"] == "sk-from-file"
    assert os.environ["HLB_PORT"] == "9001"
