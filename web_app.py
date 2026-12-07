#!/usr/bin/env python3
"""健康问答 Agent Web 服务（ChromaDB 版）。

启动:
    python web_app.py
访问:
    http://127.0.0.1:8000

检索层在进程内直接查询 chroma_data/，不需要额外的向量数据库服务。
生成后端二选一（见 config.py / .env）：
    - ollama（默认）：本地 qwen2.5，全离线
    - deepseek：DeepSeek API，需要 DEEPSEEK_API_KEY
两种模式下嵌入都由本地 Ollama 的 bge-m3 提供。
"""

from __future__ import annotations

import sys
import time
from functools import lru_cache

if __name__ == "__main__":
    from run_env import ensure_venv

    ensure_venv()

try:
    import chromadb
    import httpx
    import ollama
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse
    from pydantic import BaseModel
except ImportError as exc:  # 全局 Python 的依赖可能已损坏
    sys.exit(
        f"[ERROR] 依赖导入失败: {exc}\n"
        "        请使用项目虚拟环境安装并运行：\n"
        r"        .\.venv\Scripts\python.exe -m pip install -r requirements.txt" "\n"
        r"        .\.venv\Scripts\python.exe web_app.py"
    )

import config

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


app = FastAPI(title="健康问答 Agent", version="2.0")


# --------------------------------------------------------------------------
# 基础设施：ChromaDB 与 Ollama 客户端都做成懒加载单例
# --------------------------------------------------------------------------
@lru_cache(maxsize=1)
def get_collection():
    """进程内持久持有 chroma_data/ 的 collection。"""
    client = chromadb.PersistentClient(
        path=str(config.CHROMA_DIR),
        settings=chromadb.Settings(anonymized_telemetry=False),
    )
    try:
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=None,  # 向量由 bge-m3 手动传入
            configuration={"hnsw": {"space": "cosine"}},
        )
    except TypeError:  # 旧版 chromadb 没有 configuration 参数
        return client.get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )


@lru_cache(maxsize=1)
def _embed_client() -> "ollama.Client":
    """懒加载嵌入用的 Ollama 客户端（超时较短，避免问答请求被嵌入拖住）。"""
    return ollama.Client(host=config.OLLAMA_HOST, timeout=config.EMBED_TIMEOUT)


@lru_cache(maxsize=1)
def _gen_client() -> "ollama.Client":
    """懒加载本地生成用的 Ollama 客户端（生成较慢，单独使用更长的超时）。"""
    return ollama.Client(host=config.OLLAMA_HOST, timeout=config.GEN_TIMEOUT)


@lru_cache(maxsize=1)
def _deepseek_client() -> httpx.Client:
    """懒加载 DeepSeek API 客户端，只负责连接与超时。

    Authorization 头在每次请求时附带（见 _generate_deepseek），
    这样更换 Key 后重启服务即可生效，不需要重建客户端。
    """
    return httpx.Client(base_url=config.DEEPSEEK_BASE_URL, timeout=config.DEEPSEEK_TIMEOUT)


def _as_dict(resp) -> dict:
    """把 ollama-python 的返回值统一转成 dict。

    不同版本可能返回 dict、Pydantic 模型或普通对象，这里依次兼容：
    dict 直接用；有 model_dump()/dict() 就调用；最后退回逐属性读取。
    """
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


class AskRequest(BaseModel):
    """问答请求体。"""

    question: str  # 用户问题，长度在 ask() 中校验（不能为空，最多 2000 字）


class KnowledgeBaseEmpty(RuntimeError):
    """知识库还没初始化。"""


def embed_query(question: str) -> list[float]:
    """调用 bge-m3 把用户问题编码成 1024 维查询向量。"""
    return _as_dict(
        _embed_client().embed(model=config.EMBED_MODEL, input=[question])
    )["embeddings"][0]


def retrieve(question: str, top_k: int = config.TOP_K):
    """用 bge-m3 向量在 ChromaDB 里做 cosine 近邻检索。"""
    collection = get_collection()
    # 空库直接抛专用异常，由 /api/ask 映射成 503 并提示先建库
    if collection.count() == 0:
        raise KnowledgeBaseEmpty()

    try:
        q_emb = embed_query(question)
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(
            f"无法生成查询向量（bge-m3 由本地 Ollama 提供，请确认 Ollama 已启动）: {exc}"
        ) from exc
    res = collection.query(
        query_embeddings=[q_emb],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    # 结果按 cosine 距离升序；这里只保留提示词和前端需要的字段
    items = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        meta = meta or {}
        items.append(
            {
                "source": meta.get("source", "未知"),
                "chunk_index": meta.get("chunk_index"),
                "content": doc or "",
                "distance": float(dist),
            }
        )
    return items


def build_prompt(question: str, items) -> str:
    """把检索片段拼成上下文，并套上“只依据知识库回答”的提示词模板。

    每个片段带上来源文件，方便模型在答案里注明依据；没有检索结果时
    显式传入“未检索到相关内容”，引导模型如实说不知道而不是编造。
    """
    blocks = []
    for i, it in enumerate(items, 1):
        blocks.append(f"[片段{i}] 来源：{it['source']}\n{it['content']}")
    context = "\n\n".join(blocks) if blocks else "（未检索到相关内容）"

    return f"""你是基于《高性价比人生指南》的健康问答助手。请严格依据提供的知识库片段回答。

规则：
1. 片段足以回答时，给出明确答案，并注明依据来自哪个来源文件。
2. 片段不足以回答时，如实说“根据现有知识库，未找到直接相关的建议”，不要编造。
3. 用中文回答，简洁清晰。

如何回复：

1. **一句话结论**：这件事划不划算、该不该做、第一步是什么。
2. **先做这几条**（3 到 7 条，按上面的序）。每条一行到三行：动作（动词开头）、花掉什么、换回什么、证据等级、出处写成「第 8 节第 17 条（借条和担保）」，括号里的词取自条目标题，方便用户自己翻。
3. **别做 / 不用做的**：书里明确说不值得或有反面证据的，单列出来。
4. **书里没写的**：如实说，不要拿常识冒充书的内容。
5. 需要的话补一句复查点：什么时候回头再看一次，或者什么信号出现就改主意。

写的时候守住这几条：

- **落到谁身上要说清**。书把受益人分四档，按好处回到自己身上的可能性从高到低：① 你自己；② 配偶和直系亲属；③ 朋友、同事和其他亲属；④ 陌生人。写到第 ④ 档（救陌生人、替人担保、帮人转账）要把风险面和好处一起写：被讹、被卷进案子、被报复，不能只写好处，也不能写成一律别管。
- **「法律支持你」的事必须连过程成本一起说**。只说结果不说过程，等于把胜诉率当成收益。要交代要不要打官司、大概多久（一审普通程序按规定 6 个月内审完、可以延长，简易程序 3 个月，这是法定审限不是实际耗时）、律师费谁掏（律师费不在诉讼费用里，败诉方负担不包括它）。
- **数字照抄条目**，一个不改。条目里写了置信区间、人群、年份就一并留着；HR、RR、OR 这类写法旁边就地翻成「低约 28%」，原值不删。条目里没有的数字、症状、机制解读一律不加。
- **口语化**：按没受过专业训练的成年人能一遍读懂来写。专业名词当场用日常话解释一句，法条落到「会摊上什么后果、该怎么做」。来源栏照原样给，方便核对。
- **语气克制**，不说教，不用感叹号，简体中文。用户不按建议做是他自己的事，不追着劝。
- **政策会变**：第 7、19、21、24、31、32 节里那些金额、时限、名单，正文写了截至日期，答复里把日期带上并提醒用户自查官方渠道。
- 有「争议」标注的条目，把反方证据也说一句；标了「TODO 待核实」的，别当结论用。
- 不引知乎、公众号、搜狐这类二手转述，只给条目「来源」栏里已有的链接。

知识库片段：
{context}

用户问题：{question}

回答："""


def generate_answer(question: str, items) -> str:
    """按 config.LLM_BACKEND 选择生成后端并返回答案文本。

    - deepseek：走 DeepSeek Chat Completions；
    - ollama：走本地 qwen2.5（temperature=0.2，最多 800 token）。
    生成失败不在这里兜底，由 /api/ask 统一转成 502。
    """
    prompt = build_prompt(question, items)
    # 调试用：把最终提示词打到服务端日志（含检索片段，生产环境可移除）
    print(f"[DEBUG] prompt:\n{prompt}\n{'-'*40}")
    if config.LLM_BACKEND == "deepseek":
        return _generate_deepseek(prompt)

    resp = _gen_client().generate(
        model=config.GEN_MODEL,
        prompt=prompt,
        options={"temperature": 0.2, "num_predict": 800},
    )
    return (_as_dict(resp).get("response") or "").strip()


def _generate_deepseek(prompt: str) -> str:
    """调用 DeepSeek Chat Completions（OpenAI 兼容协议）。"""
    if not config.DEEPSEEK_API_KEY:
        raise RuntimeError(
            "未配置 DEEPSEEK_API_KEY：请在项目根目录的 .env 中填写，"
            "或设置同名环境变量后重启服务"
        )

    payload = {
        "model": config.DEEPSEEK_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,
        "max_tokens": 800,
        "stream": False,
    }
    resp = _deepseek_client().post(
        "/chat/completions",
        json=payload,
        headers={"Authorization": f"Bearer {config.DEEPSEEK_API_KEY}"},
    )
    if resp.status_code != 200:
        # 常见原因：Key 无效、余额不足、限流；把响应体前 200 字带回便于排查
        raise RuntimeError(f"DeepSeek API {resp.status_code}: {resp.text[:200]}")

    try:
        # 只取第一条候选的正文；reasoner 模型的推理内容在 reasoning_content 里，这里不需要
        content = resp.json()["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError(f"DeepSeek 返回格式异常: {resp.text[:200]}") from exc
    return (content or "").strip()


@app.post("/api/ask")
def ask(req: AskRequest):
    """问答接口：校验问题 → 向量检索 → 生成答案 → 返回答案与来源。

    错误映射：问题为空或过长返回 400，知识库为空返回 503，
    检索/生成失败（Ollama、DeepSeek、网络等）返回 502。
    """
    question = req.question.strip()
    if not question:
        raise HTTPException(400, "问题不能为空")
    if len(question) > 2000:
        raise HTTPException(400, "问题过长，请控制在 2000 字以内")

    started = time.perf_counter()  # 用于统计整个问答链路的耗时
    try:
        items = retrieve(question)
    except KnowledgeBaseEmpty:
        raise HTTPException(
            503,
            "知识库为空，请先运行 python init_chroma.py 构建索引",
        )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"检索失败: {exc}")

    try:
        answer = generate_answer(question, items)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(502, f"生成失败: {exc}")

    # 只把前端需要的字段返回；片段截断到 200 字，距离保留 4 位小数
    sources = [
        {
            "file": it["source"],
            "chunk_index": it["chunk_index"],
            "distance": round(it["distance"], 4),
            "snippet": it["content"][:200],
        }
        for it in items
    ]
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    return {"answer": answer, "sources": sources, "elapsed_ms": elapsed_ms}


@app.get("/api/health")
def health():
    """健康检查：返回知识库条数、当前生成后端、生成模型与 Key 是否配置。"""
    try:
        count = get_collection().count()
    except Exception as exc:  # noqa: BLE001
        # ChromaDB 打不开（目录损坏、被占用等）时返回 error，便于前端提示
        return {"status": "error", "detail": str(exc)}

    return {
        "status": "ok" if count > 0 else "empty",
        "count": count,
        "collection": config.COLLECTION_NAME,
        "embed_model": config.EMBED_MODEL,
        "llm_backend": config.LLM_BACKEND,
        "gen_model": config.active_gen_model(),
        # 只有 deepseek 后端才需要 Key；ollama 模式返回 null
        "key_configured": bool(config.DEEPSEEK_API_KEY) if config.LLM_BACKEND == "deepseek" else None,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    """返回内置的单页问答界面（HTML_PAGE）。"""
    return HTML_PAGE


HTML_PAGE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>健康问答 · 高性价比人生指南</title>
<style>
  :root { --bg:#f7f8fa; --card:#fff; --line:#e4e7ec; --text:#1a1a2e; --muted:#6b7280; --accent:#2563eb; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); }
  .wrap { max-width:820px; margin:0 auto; padding:32px 20px 80px; }
  h1 { font-size:22px; font-weight:600; margin:0 0 4px; }
  .sub { color:var(--muted); font-size:14px; margin-bottom:24px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px; margin-bottom:16px; }
  textarea { width:100%; min-height:90px; padding:12px; border:1px solid var(--line); border-radius:8px; font-size:15px; resize:vertical; font-family:inherit; }
  textarea:focus { outline:2px solid var(--accent); border-color:transparent; }
  .row { display:flex; align-items:center; gap:12px; margin-top:12px; }
  button { background:var(--accent); color:#fff; border:0; border-radius:8px; padding:10px 22px; font-size:15px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .hint { color:var(--muted); font-size:13px; }
  .answer { white-space:pre-wrap; line-height:1.75; font-size:15px; }
  .sources { margin-top:12px; border-top:1px dashed var(--line); padding-top:12px; }
  .source { font-size:13px; color:var(--muted); margin:6px 0; padding:8px 10px; background:#fafbfc; border-radius:6px; }
  .source b { color:var(--text); }
  .error { color:#b91c1c; }
  .loading { color:var(--accent); }
</style>
</head>
<body>
<div class="wrap">
  <h1>健康问答</h1>
  <div class="sub">《高性价比人生指南》 · ChromaDB 向量检索 · 本地 RAG Agent</div>

  <div class="card">
    <textarea id="q" placeholder="例如：低钠盐真的能降低中风风险吗？&#10;或者：朋友让我替他担保，签不签？"></textarea>
    <div class="row">
      <button id="btn" onclick="ask()">提问</button>
      <span class="hint" id="status"></span>
    </div>
  </div>

  <div class="card" id="answerCard" style="display:none">
    <div class="answer" id="answer"></div>
    <div class="sources" id="sources"></div>
  </div>
</div>

<script>
async function loadHealth() {
  try {
    const resp = await fetch('/api/health');
    const data = await resp.json();
    const status = document.getElementById('status');
    const backend = data.llm_backend === 'deepseek' ? 'DeepSeek API' : '本地 Ollama';
    if (data.llm_backend === 'deepseek' && data.key_configured === false) {
      status.textContent = '未配置 DEEPSEEK_API_KEY，请写入 .env 后重启';
      status.className = 'error';
    } else if (data.status === 'empty') {
      status.textContent = '知识库为空，请先运行 python init_chroma.py';
      status.className = 'error';
    } else if (data.count) {
      status.textContent = `知识库：${data.count} 个片段 · ${backend} / ${data.gen_model}`;
    }
  } catch (e) { /* 健康检查失败不阻塞提问 */ }
}
loadHealth();

document.getElementById('q').addEventListener('keydown', (e) => {
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') ask();
});

async function ask() {
  const q = document.getElementById('q').value.trim();
  if (!q) return;
  const btn = document.getElementById('btn');
  const status = document.getElementById('status');
  const card = document.getElementById('answerCard');
  btn.disabled = true;
  status.textContent = '检索并生成中…';
  status.className = 'loading';
  card.style.display = 'none';

  try {
    const resp = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: q})
    });
    const data = await resp.json();
    if (!resp.ok) throw new Error(data.detail || '请求失败');

    document.getElementById('answer').textContent = data.answer || '（无回答）';

    const src = document.getElementById('sources');
    src.replaceChildren();
    if (data.sources && data.sources.length) {
      const title = document.createElement('div');
      title.style.cssText = 'font-size:13px;font-weight:600;margin-bottom:6px;';
      title.textContent = '参考来源';
      src.appendChild(title);
      data.sources.forEach(s => {
        const div = document.createElement('div');
        div.className = 'source';
        const head = document.createElement('b');
        head.textContent = s.file;
        div.appendChild(head);
        div.appendChild(document.createTextNode(
          (s.chunk_index != null ? ' · 块 ' + s.chunk_index : '') + ' · 距离 ' + s.distance
        ));
        div.appendChild(document.createElement('br'));
        div.appendChild(document.createTextNode(s.snippet || ''));
        src.appendChild(div);
      });
    }
    card.style.display = 'block';
    status.textContent = data.elapsed_ms != null ? `用时 ${data.elapsed_ms} ms` : '';
    status.className = 'hint';
  } catch (e) {
    status.textContent = e.message;
    status.className = 'error';
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


if __name__ == "__main__":
    # 本地启动入口；生产环境也可以用 uvicorn 命令直接跑 app
    import uvicorn

    uvicorn.run(app, host=config.WEB_HOST, port=config.WEB_PORT)
