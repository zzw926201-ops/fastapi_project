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
└── .gitignore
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

## 已知限制

- 对话历史存在进程内存中，重启即丢失，不支持多进程部署（如需持久化可换 Redis / SQLite）
- 未做鉴权与限流，仅适合本地学习与演示
- `app/services/llm/` 下的适配器暂未接入主流程，保留作后续扩展
