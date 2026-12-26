# fastapi_project

一个基于 **FastAPI + LangChain + DeepSeek** 的智能客服对话服务示例。后端提供同步对话、SSE 流式对话、会话重置、结构化字段抽取接口，前端用 Streamlit 搭建聊天界面。

## 功能特性

- **多会话隔离**：按 `session_id` 维护对话历史，进程内存实现，默认保留最近 3 轮
- **同步对话**：`POST /api/chat`，一次性返回完整回复
- **流式对话**：`POST /api/chat/stream`，基于 SSE 逐块推送，前端边收边渲染
- **结构化抽取**：`POST /api/extract`，基于 Pydantic + `with_structured_output` 抽取 `intent / emotion / order_id`
- **集中配置**：`app/config.py` 统一读取 `.env` 并提供默认值
- **统一响应结构**：`{code, msg, data}`，参数校验失败返回 400、未知异常返回 500，均走同一套结构
- **参数校验**：Pydantic 限制消息长度 1~1000 字、`temperature` 取值 0~2

## 技术栈

- **后端**：FastAPI、LangChain、DeepSeek、Uvicorn、Pydantic
- **前端**：Streamlit
- **语言**：Python 3.11+

## 目录结构

```
├── app/
│   ├── main.py                      # FastAPI 入口、路由、异常处理
│   ├── config.py                    # 配置集中管理（从 .env 读取）
│   ├── core/
│   │   └── conversation.py          # 对话历史管理器（多 session 隔离）
│   ├── prompts/
│   │   └── system_prompts.py        # 系统提示词与欢迎语
│   └── services/
│       ├── langchain_service.py     # 提示词 | 模型 | 解析器 的链式调用 + 抽取
│       └── llm/                     # OpenAI/DeepSeek 适配器（预留，暂未接入主流程）
├── frontend/
│   ├── streamlit_app.py             # Streamlit 聊天界面（调用后端 8000 端口）
│   ├── text_app.py                  # 文本输入版最小界面
│   └── 07_chat.py                   # 早期聊天页草稿
├── text_chain.py                    # LangChain 链的独立脚本示例
├── text_langchain.py                # 最简 LangChain 调用示例
├── test_prompt.py                   # 提示词调试脚本
├── requirements.txt                 # pip freeze 全量依赖
├── .env.example                     # 环境变量模板
├── .gitignore
└── day5/                            # Day5：Chroma 向量数据库 RAG 版（基于 day4 复制演进）
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置密钥

```bash
cp .env.example .env
# 编辑 .env，填入 DEEPSEEK_API_KEY
```

> Windows 下可用 `copy .env.example .env`。

### 3. 启动后端

> 必须在项目根目录（`app` 包所在目录）下启动，因为包路径是 `app.xxx`。

```bash
uvicorn app.main:app --reload --port 8000
```

### 4. 启动前端

```bash
streamlit run frontend/streamlit_app.py
```

### 5. 打开接口文档

访问 <http://127.0.0.1:8000/docs> 查看并调试接口。

## 接口一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 服务信息 |
| GET | `/health` | 健康检查 |
| POST | `/api/chat` | 同步对话，返回 `reply` 与 `session_id` |
| POST | `/api/chat/stream` | SSE 流式对话，`data: {"content", "done"}` |
| POST | `/api/chat/reset?session_id=xxx` | 清空指定会话历史 |
| POST | `/api/extract` | 结构化字段抽取（`intent` / `emotion` / `order_id`） |

请求示例：

```bash
curl -X POST http://127.0.0.1:8000/api/chat \
  -H "Content-Type: application/json" \
  -d '{"message":"你好","session_id":"demo","temperature":0.7}'
```

## Day5：Chroma 向量数据库 RAG 版（`day5/`）

> `day5/` 是从 day4 代码复制演进而来，按天区分；在智能客服基础上接入 **Chroma 向量数据库持久化 RAG**，并支持**知识库未命中时联网搜索兜底**。

### 新增能力

- **Chroma 向量库**：知识库文档向量化后持久化到 `day5/chroma_db/`（集合默认 `knowledge`），重启无需重新向量化
- **RAG 检索**：`VectorStore` 封装 `add_documents / search / clear / count / metadata 过滤`，检索结果带 `source / type / chunk_id / distance / similarity`
- **联网搜索兜底**：当知识库最高相似度低于阈值（默认 `0.45`）时，调用 DuckDuckGo（`ddgs`）搜索补充；来源会标注为 `kb` 或 `web`
- **RAG 前端**：`day5/frontend/streamlit_app.py` 调用 `/api/rag/stream`，流式展示回答与引用来源

### 目录（`day5/`）

```
day5/
├── app/
│   ├── main.py                      # FastAPI 入口（含 /api/rag/* 接口）
│   ├── config.py                    # 根目录 .env 配置（Chroma、知识库、联网搜索）
│   ├── knowledge_base/              # 知识库源文档（faq/产品手册/会员权益/智核公司简介.docx）
│   ├── prompts/system_prompts.py
│   ├── rag/
│   │   ├── embeddings.py            # Embedding 模型封装
│   │   ├── knowledge_base.py        # 知识库目录加载
│   │   ├── retriever.py             # 手写检索（Day5 内存版）
│   │   ├── vector_store.py          # Chroma 向量数据库封装（持久化）
│   │   └── __init__.py
│   └── services/
│       ├── langchain_service.py
│       ├── rag_service.py           # 知识库→Chroma→RAG 问答 + 联网兜底
│       ├── web_search_service.py    # DuckDuckGo 联网搜索
│       └── __init__.py
├── frontend/streamlit_app.py        # RAG 聊天前端
├── demo_01_embedding.py
├── demo_02_search.py
├── demo_03_rag_qa.py
├── test_chroma_1.py                 # 第一个 Chroma 示例
├── test_chroma_collection.py        # 集合操作
├── test_chroma_multi_collections.py # 多集合
├── test_chroma_basic.py             # 练习1：Chroma 增删查
└── test_rag_full.py                 # 知识库 → Chroma 入库 → 检索
```

### day5 启动方式

```powershell
# 1) 首次/需要重建向量库时：把知识库向量化写入 Chroma
cd F:\my_fastapi_project\day5
..\venv\Scripts\python.exe test_rag_full.py

# 2) 启动后端（默认 127.0.0.1:8000）
..\venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8000

# 3) 启动前端（默认 127.0.0.1:8501，访问后端 8000）
..\venv\Scripts\streamlit.exe run frontend\streamlit_app.py
```

> 如果根目录服务与 day5 同时启动，请修改 `.env` 的 `PORT` 或 `--port`，前端会自动按 `config.HOST/config.PORT` 请求后端。
> `day5/chroma_db/` 为本地运行数据，已在 `.gitignore` 中忽略，不提交。

### day5 新增接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/api/rag/status` | Chroma 知识库状态（条数/来源/集合/联网搜索配置） |
| POST | `/api/rag/reload` | 重新读取知识库目录并重建 Chroma 向量集合 |
| POST | `/api/rag/search` | 仅检索 Chroma（`question`, `top_k`） |
| POST | `/api/rag/ask` | 非流式 RAG 问答，返回 `answer / sources / used_web` |
| POST | `/api/rag/stream` | SSE 流式 RAG 问答，先推送来源 meta，结束后推送 `sources` |

### 相关环境变量（根目录 `.env`）

```dotenv
EMBEDDING_MODEL=BAAI/bge-small-zh-v1.5
KNOWLEDGE_BASE_DIR=day5/app/knowledge_base
CHROMA_DB_DIR=day5/chroma_db
CHROMA_COLLECTION_NAME=knowledge
RAG_WEB_FALLBACK_THRESHOLD=0.45
WEB_SEARCH_ENABLED=true
WEB_SEARCH_PROVIDER=ddgs
WEB_SEARCH_TOP_K=3
WEB_SEARCH_REGION=wt-wt
WEB_SEARCH_MAX_RESULTS=5
```

## 已知限制

- 对话历史存在进程内存中，重启即丢失，不支持多进程部署（如需持久化可换 Redis / SQLite）
- 未做鉴权与限流，仅适合本地学习与演示
- `app/services/llm/` 下的适配器暂未接入主流程，保留作后续扩展
