# app/main.py

import json
import os
import sys
import uuid
from pathlib import Path

# 确保无论从项目根目录还是 day5 目录启动，都优先使用 day5/app 下的 app 包
# （项目根目录也有一个 app 包，避免被它遮蔽导致找不到 app.services.rag_service）
DAY5_ROOT = Path(__file__).resolve().parents[1]
if str(DAY5_ROOT) not in sys.path:
    sys.path.insert(0, str(DAY5_ROOT))

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import config
from app.core.conversation import ConversationManager
from app.services.langchain_service import LangChainChatService
from app.services.rag_service import RagService

# 创建 FastAPI 应用
app = FastAPI(
    title="智能客服系统",
    description="Day04：初期项目整合（配置管理 + 依赖管理 + 可交付结构）",
    version="4.0.0",
)

# 允许本地前端/调试调用
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 对话历史管理器：按 session_id 隔离，最多保留 config.MAX_HISTORY 轮
conversation_manager = ConversationManager(max_history=config.MAX_HISTORY)

if config.validate():
    # LangChain 对话服务：内部负责取历史、调模型、保存历史
    langchain_service = LangChainChatService(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.BASE_URL,
        model=config.DEEPSEEK_MODEL,
        conversation_manager=conversation_manager,
    )
    # RAG 服务：初始化时加载 Embedding 模型、知识库并构建向量索引
    try:
        rag_service = RagService(
            api_key=config.DEEPSEEK_API_KEY,
            base_url=config.BASE_URL,
            model=config.DEEPSEEK_MODEL,
        )
    except Exception as e:
        rag_service = None
        print(f"⚠️ RAG 服务初始化失败: {e}")
else:
    langchain_service = None
    rag_service = None
    print("⚠️ 未设置 DEEPSEEK_API_KEY，请在 .env 中配置")


class ChatRequest(BaseModel):
    """对话请求体"""
    message: str = Field(..., min_length=1, max_length=1000, description="用户消息")
    session_id: str | None = Field(None, description="会话ID，可选")
    temperature: float = Field(
        config.DEFAULT_TEMPERATURE, ge=0, le=2, description="温度参数"
    )


class ExtractRequest(BaseModel):
    """结构化抽取请求体"""
    text: str = Field(..., min_length=1, max_length=1000, description="待抽取文本")


class RagAskRequest(BaseModel):
    """RAG 问答请求体"""
    question: str = Field(..., min_length=1, max_length=1000, description="用户问题")
    top_k: int = Field(3, ge=1, le=10, description="检索知识条数")
    temperature: float = Field(0.3, ge=0, le=2, description="温度参数")


class RagSearchRequest(BaseModel):
    """RAG 纯检索请求体"""
    question: str = Field(..., min_length=1, max_length=1000, description="检索问题")
    top_k: int = Field(3, ge=1, le=10, description="返回条数")


def success_response(data=None, msg="success"):
    """统一成功响应：code=0"""
    return {"code": 0, "msg": msg, "data": data}


def error_response(code: int, msg: str, data=None):
    """统一错误响应：code 非 0"""
    return {"code": code, "msg": msg, "data": data}


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Pydantic 参数校验失败 → 400 统一结构"""
    errors = [
        {"field": ".".join(str(x) for x in e["loc"]), "msg": e["msg"]}
        for e in exc.errors()
    ]
    return JSONResponse(
        status_code=400,
        content=error_response(400, "请求参数校验失败", errors),
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """主动抛出的 HTTPException → 统一结构"""
    return JSONResponse(
        status_code=exc.status_code,
        content=error_response(exc.status_code, str(exc.detail)),
    )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """未知异常 → 500 统一结构"""
    return JSONResponse(
        status_code=500,
        content=error_response(500, f"服务器内部错误: {str(exc)}"),
    )


@app.get("/")
def root():
    return success_response(data={
        "service": "智能客服系统",
        "version": "4.0.0",
        "status": "running",
    })


@app.get("/health")
def health():
    return success_response(data={"status": "healthy"})


@app.post("/api/chat")
def chat_api(request: ChatRequest):
    """
    同步对话接口。
    路由只负责：取 session_id、调 service、返回统一响应。
    历史会话由 LangChainChatService 内部的 ConversationManager 维护。
    """
    if langchain_service is None:
        return error_response(500, "LangChain 服务未初始化，请检查 DEEPSEEK_API_KEY")

    # 没传 session_id 就自动生成，前端应保存返回值并复用
    session_id = request.session_id or str(uuid.uuid4())

    try:
        # 业务逻辑全部在 service 里
        reply = langchain_service.chat(
            session_id=session_id,
            message=request.message,
            temperature=request.temperature,
        )
        return success_response(data={
            "reply": reply,
            "session_id": session_id,
        })
    except Exception as e:
        return error_response(500, f"对话服务异常: {str(e)}")


@app.post("/api/chat/stream")
def chat_stream(request: ChatRequest):
    """
    流式对话接口：SSE 逐块返回。
    chain.stream() 在 LangChainChatService.stream_chat 内部调用。
    """
    if langchain_service is None:
        raise HTTPException(status_code=500, detail="LangChain 服务未初始化")

    session_id = request.session_id or str(uuid.uuid4())

    def generate():
        try:
            # 逐块拿到字符串
            for chunk in langchain_service.stream_chat(
                session_id=session_id,
                message=request.message,
                temperature=request.temperature,
            ):
                # SSE 格式：data: {...}\n\n
                # ensure_ascii=False 避免中文变成 \uXXXX
                payload = {"content": chunk, "done": False}
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"

            # 结束标记
            done_payload = {
                "content": "[DONE]",
                "done": True,
                "session_id": session_id,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"

        except Exception as e:
            # 流式异常也通过 SSE 返回，前端能显示
            err_payload = {
                "content": f"❌ 流式对话异常: {str(e)}",
                "done": True,
                "session_id": session_id,
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/chat/reset")
def reset_chat(session_id: str = "default"):
    """清空指定 session 的对话历史"""
    conversation_manager.clear_session(session_id)
    return success_response(
        data={"session_id": session_id},
        msg="会话历史已重置",
    )


@app.post("/api/extract")
def extract_api(request: ExtractRequest):
    """结构化抽取接口：从文本中提取工单字段"""
    if langchain_service is None:
        return error_response(500, "LangChain 服务未初始化，请检查 DEEPSEEK_API_KEY")
    try:
        data = langchain_service.extract(request.text)
        return success_response(data=data)
    except Exception as e:
        return error_response(500, f"抽取服务异常: {str(e)}")


@app.get("/api/rag/status")
def rag_status():
    """RAG 知识库（Chroma）状态"""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG 服务未初始化")
    return success_response(data=rag_service.status())


@app.post("/api/rag/reload")
def rag_reload():
    """重新加载知识库目录并重建 Chroma 向量集合"""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG 服务未初始化")
    count = rag_service.reload_knowledge_base()
    return success_response(msg="知识库已重新加载", data={"loaded": count, **rag_service.status()})


@app.post("/api/rag/search")
def rag_search(request: RagSearchRequest):
    """仅检索 Chroma 向量库，不调用大模型"""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG 服务未初始化")
    results = rag_service.search(request.question, top_k=request.top_k)
    return success_response(data={"question": request.question, "results": results, "count": len(results)})


@app.post("/api/rag/ask")
def rag_ask(request: RagAskRequest):
    """RAG 问答（非流式），返回答案和引用来源（含知识库/联网来源）"""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG 服务未初始化")
    result = rag_service.ask(request.question, top_k=request.top_k)
    return success_response(data=result)


@app.post("/api/rag/stream")
def rag_stream(request: RagAskRequest):
    """RAG 流式问答：先检索 Chroma，必要时联网兜底，再流式返回答案。最后一条 SSE 带 sources。"""
    if rag_service is None:
        raise HTTPException(status_code=503, detail="RAG 服务未初始化")

    def generate():
        sources = []
        used_web = False
        try:
            for chunk in rag_service.chat_stream(request.question, top_k=request.top_k):
                # 服务层先 yield 元信息：{"__meta__": {"sources": ..., "used_web": ...}}
                if isinstance(chunk, dict) and "__meta__" in chunk:
                    meta = chunk.get("__meta__") or {}
                    sources = meta.get("sources") or []
                    used_web = bool(meta.get("used_web"))
                    meta_payload = {
                        "content": "",
                        "done": False,
                        "meta": True,
                        "sources": sources,
                        "used_web": used_web,
                    }
                    yield f"data: {json.dumps(meta_payload, ensure_ascii=False)}\n\n"
                    continue

                data = json.dumps({"content": chunk, "done": False}, ensure_ascii=False)
                yield f"data: {data}\n\n"

            done_payload = {
                "content": "[DONE]",
                "done": True,
                "sources": sources,
                "used_web": used_web,
                "question": request.question,
            }
            yield f"data: {json.dumps(done_payload, ensure_ascii=False)}\n\n"
        except Exception as e:
            err_payload = {
                "content": f"\n[RAG错误] {str(e)}",
                "done": True,
                "sources": sources,
                "used_web": used_web,
                "error": str(e),
            }
            yield f"data: {json.dumps(err_payload, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


if __name__ == "__main__":
    if langchain_service is None:
        print("⚠️ 请先在 .env 中配置 DEEPSEEK_API_KEY")
    else:
        print("✅ DeepSeek API 配置成功")
        if rag_service is None:
            print("⚠️ RAG 服务未初始化")
        else:
            rag_service.ensure_ready()
            print(
                f"✅ RAG 知识库已加载 {rag_service.vector_store.count()} 条知识"
                f"（Chroma 集合：{rag_service.vector_store.collection_name}）"
            )
        print(f"🚀 启动：uvicorn app.main:app --reload --port {config.PORT}")
        uvicorn.run(app, host=config.HOST, port=config.PORT)
