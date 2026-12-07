# 健康问答 Agent（ChromaDB + bge-m3）

基于《高性价比人生指南》（[HowToLiveBetter](https://github.com/eternity4719/HowToLiveBetter)）的本地 RAG 问答应用，实现 [`需求文档.md`](需求文档.md) v2.0 的检索方案，并扩展了生成后端。

**数据流：**

```
离线建库：book/*.md → 按字符切块 → Ollama bge-m3 生成 1024 维向量 → ChromaDB（chroma_data/）
在线问答：问题 → bge-m3 → ChromaDB cosine 检索 Top-5 → 拼接提示词 → DeepSeek / 本地 qwen → 答案 + 来源
```

- **检索**始终在本地：bge-m3（Ollama）+ ChromaDB 嵌入式向量库。
- **生成**二选一：DeepSeek API（质量高，需 Key）或本地 qwen2.5（全离线，需额外拉模型）。

## 当前状态（本机）

| 项目 | 状态 |
|---|---|
| 知识库 | 已构建：35 个 Markdown → **1283 个 chunk**（耗时约 103 秒） |
| 嵌入模型 | Ollama 已装 `bge-m3`（1.2 GB） |
| 生成后端 | [.env](.env) 配置为 `deepseek` / `deepseek-chat`，Key 已填写 |
| 本地生成模型 | **未安装** qwen2.5（当前不需要；切回本地模式时再 `ollama pull`） |
| 测试 | 40 个用例全部通过 |

已经跑通过一次真实问答：检索命中 `book/02-不要慢慢死.md` 中低钠盐的随机对照试验，DeepSeek 生成带出处和限定条件的答案，耗时约 3.5 秒。

## 功能

- **建库脚本**：克隆仓库 → 切块（默认 1200 字符 / 150 重叠）→ 批量调用 bge-m3 → `upsert` 写入；chunk ID 为 `md5(文件相对路径::块序号)`，重复运行幂等。
- **向量检索**：ChromaDB `PersistentClient` 持久化到 `chroma_data/`，HNSW + cosine，进程内查询，无独立数据库服务。
- **生成可切换**：`HLB_LLM_BACKEND=deepseek|ollama`，换生成后端不需要重建索引。
- **Web 界面**：单页提问页，展示答案、来源文件、块序号、cosine 距离和片段；支持 `Ctrl+Enter` 提交。
- **健康检查**：`/api/health` 返回知识库条数、当前后端、生成模型、Key 是否配置。
- **错误处理**：空问题 400、超长问题 400、空知识库 503、Ollama/DeepSeek 异常 502，并给出可操作提示。
- **环境自洽**：脚本启动时若发现当前不是项目 `.venv`，会自动切换（见 [run_env.py](run_env.py)），避免误用全局 Python 的依赖冲突。

## 目录结构

```
.
├── 需求文档.md              # 需求与设计说明（v2.0）
├── config.py                # 集中配置：路径、模型、切块、检索、端口
├── run_env.py               # 自动切换到项目 .venv
├── init_chroma.py           # 建库：克隆 → 切块 → 嵌入 → 写入 ChromaDB
├── web_app.py               # FastAPI 服务 + 单页前端
├── .env                     # 本地私有配置（Key，已 gitignore，不提交）
├── .env.example             # 配置模板
├── requirements.txt         # 运行依赖
├── requirements-dev.txt     # 测试依赖
├── pytest.ini
├── tests/
│   ├── conftest.py          # 假嵌入、临时 collection、测试隔离
│   ├── test_chunking.py     # 切块边界、重叠、参数校验
│   ├── test_store.py        # 持久化、幂等 upsert、cosine 检索
│   ├── test_api.py          # /api/ask、/api/health、错误码、页面
│   └── test_deepseek.py     # DeepSeek 请求构造、错误处理、.env 解析
├── chroma_data/             # 已生成：向量库本体（HNSW 索引 + 原文 + 元数据）
└── howtolivebetter_data/    # 已克隆：源 Markdown（book/*.md）
```

## 快速开始

### 0. 前置条件

- Python 3.10+、Git
- [Ollama](https://ollama.com/download) 已安装并运行
- 远程生成需要 DeepSeek API Key；本地生成需要 `qwen2.5`

> 本机当前已具备 `.venv`、`bge-m3` 和 `chroma_data/`，日常只需要「启动 Web 服务」一步；换一台机器则从第 1 步开始。

### 1. 安装依赖（仅首次）

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

```bash
# macOS / Linux
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 2. 拉取模型

```bash
ollama pull bge-m3          # 嵌入模型，必装（1024 维）
ollama pull qwen2.5:7b      # 仅本地生成需要；内存紧张可换 qwen2.5:3b(可不执行，可以用线上deepseek llm)
ollama list
```

### 3. 配置生成后端

复制模板并按需修改（**本仓库已存在填好 Key 的 `.env`，直接编辑即可，不要覆盖**）：

```powershell
Copy-Item .env.example .env   # 仅首次配置时执行
```

```ini
# DeepSeek 生成（推荐，需要 Key）
HLB_LLM_BACKEND=deepseek
DEEPSEEK_API_KEY=sk-你的key
DEEPSEEK_MODEL=deepseek-chat

# 或者：本地 Ollama 生成
# HLB_LLM_BACKEND=ollama
# HLB_GEN_MODEL=qwen2.5:7b
```

`.env` 已加入 `.gitignore`；真实环境变量优先于 `.env`。修改后需重启服务。

### 4. 构建知识库（仅首次，已完成可跳过）

```powershell
.\.venv\Scripts\python.exe init_chroma.py
```

脚本行为：`howtolivebetter_data/book/` 不存在或为空时浅克隆仓库；按字符切块并在段落边界优先断开；每 8 块调用一次 bge-m3；用稳定 ID `upsert` 写入 `chroma_data/`。

典型输出（首次建库）：

```
[OK] Ollama 可用，bge-m3 已就绪
[OK] 获取 35 个 Markdown 文件
[OK] ChromaDB 已就绪，集合: howtolivebetter，当前条数: 0
  [1/35] 01-不要早死.md  →  101 chunks
  ...
[完成] 本次写入 1283 个 chunk，共 1283 条；持久化目录: ...\chroma_data
[耗时] 103.5s
[验证] 检索测试:
  - book/02-不要慢慢死.md  (cosine_distance=0.2737)  ...
```

已有 `book/` 时，第二行会显示 `[OK] 知识库已存在: ...（35 个 Markdown 文件）`。

`[验证]` 会用「低钠盐 降低 中风 风险」查一次库并打印前 3 条，距离越小越相关。

### 5. 启动 Web 服务

```powershell
.\.venv\Scripts\python.exe web_app.py
```

浏览器打开 <http://127.0.0.1:8000>。按 `Ctrl+C` 停止。

- 直接 `python web_app.py` 也可以：脚本会自动切换到 `.venv` 并打印提示。
- 默认只监听 `127.0.0.1`，没有鉴权，不要直接暴露到公网。
- **Ollama 必须保持运行**（嵌入用）；ChromaDB 不需要额外进程。

## 生成后端对比

| | DeepSeek API | 本地 qwen2.5 |
|---|---|---|
| 配置 | `HLB_LLM_BACKEND=deepseek` + Key | `HLB_LLM_BACKEND=ollama` |
| 模型 | `deepseek-chat`（或 `deepseek-reasoner`） | `qwen2.5:7b` / `qwen2.5:3b` |
| 依赖 | 网络 + API Key | 本地模型（4.7 GB / 1.9 GB） |
| 优点 | 回答质量高、不占内存 | 完全离线、无调用费用 |
| 缺点 | 按 token 计费；问题与检索片段会上传云端 | 需要下载模型；7B 质量弱于 DeepSeek |

切换后端只改 `.env` 并重启，**不需要重建索引**。只有更换嵌入模型才必须删除 `chroma_data/` 重建。

## HTTP API

### `POST /api/ask`

请求：

```json
{"question": "低钠盐真的能降低中风风险吗？"}
```

响应（真实节选）：

```json
{
  "answer": "能。根据片段1和片段2（来源均为 book/02-不要慢慢死.md），在中国农村做的一项随机对照试验……",
  "sources": [
    {"file": "book/02-不要慢慢死.md", "chunk_index": 17, "distance": 0.263,
     "snippet": "95 人，都是得过卒中的人或者 60 岁以上的高血压病人……"}
  ],
  "elapsed_ms": 3574
}
```

- `sources` 默认返回 5 条（`HLB_TOP_K`），`snippet` 截断到 200 字符，`distance` 为 cosine 距离，保留 4 位小数。
- 请求问题为空或超过 2000 字返回 400。

| 状态码 | 含义 |
|---|---|
| 200 | 正常返回 |
| 400 | 问题为空 / 超过 2000 字 |
| 422 | 请求体缺 `question` 字段或类型不对（FastAPI 校验） |
| 502 | 检索或生成失败（Ollama 未启动、DeepSeek Key 无效或欠费、网络不通） |
| 503 | 知识库为空，需先运行 `init_chroma.py` |

### `GET /api/health`

```json
{"status": "ok", "count": 1283, "collection": "howtolivebetter",
 "embed_model": "bge-m3", "llm_backend": "deepseek",
 "gen_model": "deepseek-chat", "key_configured": true}
```

- `status`：`ok`（有数据）/ `empty`（空库）/ `error`（ChromaDB 打不开，附 `detail`）。
- `key_configured`：仅 `deepseek` 后端有值；`false` 表示 `.env` 里没填 Key。

### `GET /`

返回单页问答界面。

## 配置项

配置集中在 [config.py](config.py)，可用环境变量或 `.env` 覆盖。

| 变量 | 默认值 | 说明 |
|---|---|---|
| `HLB_CHROMA_DIR` | `<项目>/chroma_data` | 向量库目录 |
| `HLB_WORK_DIR` | `<项目>/howtolivebetter_data` | 源仓库克隆目录 |
| `HLB_REPO_URL` | 官方仓库地址 | 可换镜像或私有 fork |
| `HLB_COLLECTION` | `howtolivebetter` | collection 名 |
| `HLB_EMBED_MODEL` | `bge-m3` | 嵌入模型（Ollama） |
| `HLB_LLM_BACKEND` | 有 Key 则 `deepseek`，否则 `ollama` | 生成后端 |
| `DEEPSEEK_API_KEY` | 空 | DeepSeek API Key |
| `DEEPSEEK_MODEL` | `deepseek-chat` | DeepSeek 模型 |
| `DEEPSEEK_BASE_URL` | `https://api.deepseek.com` | OpenAI 兼容网关地址 |
| `HLB_DEEPSEEK_TIMEOUT` | `120` 秒 | DeepSeek 请求超时 |
| `HLB_GEN_MODEL` | `qwen2.5:7b` | 本地生成模型 |
| `OLLAMA_HOST` | `http://127.0.0.1:11434` | Ollama 地址 |
| `HLB_EMBED_TIMEOUT` / `HLB_GEN_TIMEOUT` | `120` / `300` 秒 | Ollama 超时 |
| `HLB_CHUNK_SIZE` | `1200` | 切块字符数 |
| `HLB_CHUNK_OVERLAP` | `150` | 相邻块重叠（必须小于 chunk size） |
| `HLB_BATCH_SIZE` | `8` | 每批嵌入条数 |
| `HLB_TOP_K` | `5` | 检索返回片段数 |
| `HLB_HOST` / `HLB_PORT` | `127.0.0.1` / `8000` | Web 监听地址 |

示例：

```powershell
$env:HLB_PORT = "8080"
.\.venv\Scripts\python.exe web_app.py
```

## 测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

40 个用例全部离线运行（假嵌入 + 临时 ChromaDB + 假 Ollama + `httpx.MockTransport` 假 DeepSeek），不需要真实模型或 Key：

- 切块：段落边界、精确重叠、非法参数、超大 overlap 终止
- 存储：目录持久化、幂等 upsert、内容更新、cosine 距离范围、元数据
- 接口：问答成功、400、502、503、健康检查、页面渲染
- DeepSeek：请求 URL/鉴权/模型/提示词构造、缺 Key、401、返回格式异常、`.env` 解析

## 与需求文档的差异

需求文档 v2.0 给的是完整示例代码；本项目在其基础上做了以下调整，接口和检索方案保持一致：

1. **ChromaDB 1.x 兼容**：优先用 `configuration={"hnsw": {"space": "cosine"}}`，旧版回退到 `metadata={"hnsw:space": "cosine"}`；关闭匿名遥测。
2. **Ollama 健壮性**：显式超时、嵌入失败重试 3 次、兼容模型列表的新旧返回结构；Ollama 未启动时给出可操作报错。
3. **懒加载与空库处理**：collection 在首次请求时打开，`chroma_data/` 缺失不会导致启动崩溃；空库返回 503 并提示建库。
4. **切块参数校验**：`overlap >= size` 直接抛 `ValueError`（文档算法在此情况下会死循环或几乎不前进）。
5. **路径**：默认基于项目目录，而不是当前工作目录。
6. **前端**：来源片段用 `textContent` 渲染（文档用 `innerHTML`，知识库文本存在注入风险）；增加 `Ctrl+Enter`、知识库条数/后端提示、错误提示。
7. **生成后端可选**：新增 `HLB_LLM_BACKEND` 与 DeepSeek `/chat/completions` 调用；默认仍是文档的 Ollama 方案（未配置 Key 时）。
8. **依赖**：文档 `pip install` 中的 `requests` 未被使用，未列入依赖；DeepSeek 调用使用 `httpx`。

## 常见问题

**Q：运行时报 `ImportError: cannot import name '_ExtendedAttributes' from 'opentelemetry.util.types'`？**
这是**全局 Python** 里 chromadb 与 opentelemetry 版本冲突，与项目无关。脚本会自动切换到 `.venv`；若仍报错，说明 `.venv` 缺失或依赖不完整：

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe init_chroma.py
```

**Q：选了 DeepSeek，但提示「未配置 DEEPSEEK_API_KEY」或 401？**
检查 `.env` 中 `DEEPSEEK_API_KEY=` 后是否有值、有无多余引号或空格；改完要重启服务。401 也可能是 Key 失效或欠费。

**Q：用 DeepSeek 还需要 Ollama 吗？**
需要。DeepSeek 只负责生成，检索用的 bge-m3 仍由本地 Ollama 提供。

**Q：检索距离普遍 0.8 以上？**
`cosine_distance` 越小越相关。先确认入库与查询用的是同一个嵌入模型；换过嵌入模型必须删除 `chroma_data/` 重建，即使维度相同也不能混用。当前 bge-m3 的相关片段通常在 0.2～0.5。

**Q：端口 8000 被占用？**
换端口：`$env:HLB_PORT = "8001"`，再启动。也要检查是否有残留的 `python` 进程。

**Q：chunk 太大或太碎？**
调 `HLB_CHUNK_SIZE` / `HLB_CHUNK_OVERLAP`（如 1500～1800），删除 `chroma_data/` 后重建。单条建议通常几百字，1200 字符大约覆盖 1～2 条。

**Q：想切回本地 qwen？**
`ollama pull qwen2.5:7b`，然后把 `.env` 里的 `HLB_LLM_BACKEND` 改成 `ollama`（或整行删掉，无 Key 时也会回退到 `ollama`），重启服务；无需重建索引。

**Q：没有网络或 GitHub 下载慢？**
`init_chroma.py` 克隆仓库需要访问 GitHub；如果 `howtolivebetter_data/book/*.md` 已存在则跳过克隆。

**Q：多个进程同时打开 `chroma_data/` 会冲突吗？**
建库脚本写、Web 服务只读，正常使用不冲突；避免两个写入进程同时高频写入同一目录。

## 已知限制

- 单用户本地应用：无登录、无鉴权、无限流，默认只绑定 `127.0.0.1`。
- 非流式输出：需要等生成完成才返回，长回答时页面会等待数秒。
- 向量检索为进程内 HNSW，适合当前万级 chunk；文档量到十万级时再考虑独立向量库或分片。
- 重建索引是全量重新嵌入（幂等覆盖），没有增量更新。
- DeepSeek 模式会把问题与检索片段发送到云端，并按 token 计费。
