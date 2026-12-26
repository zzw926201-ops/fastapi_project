import json
import sys
import uuid
from pathlib import Path

import requests
import streamlit as st

# 兼容两种启动方式：
# 1) 在 day5 目录运行：streamlit run frontend\streamlit_app.py
# 2) 在 frontend 目录运行：streamlit run streamlit_app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import config
from app.prompts.system_prompts import WELCOME_MESSAGE

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="智能客服系统（RAG）",
    page_icon="💬",
    layout="centered",
)

API_BASE = f"http://{config.HOST}:{config.PORT}"


def render_sources(sources):
    """展示 RAG 引用来源"""
    if not sources:
        return
    with st.expander(f"📚 引用来源（{len(sources)} 条）"):
        for i, src in enumerate(sources, 1):
            source = src.get("source", "未知来源")
            text = src.get("text", "")
            similarity = src.get("similarity")
            sim_text = (
                f"（相似度 {similarity:.3f}）"
                if isinstance(similarity, (int, float))
                else ""
            )
            st.markdown(f"**[{i}]《{source}》**{sim_text}")
            st.markdown(text)


# ---------- 标题 ----------
st.title("智能客服系统")
st.caption("Day05 · FastAPI + LangChain + RAG + Streamlit（知识库流式问答）")

# ---------- 初始化会话状态 ----------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "id": uuid.uuid4().hex,
            "role": "assistant",
            "content": WELCOME_MESSAGE,
            "sources": [],
        }
    ]


# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown("### 设置")
    top_k = st.slider(
        "检索条数 top_k",
        min_value=1,
        max_value=10,
        value=3,
        step=1,
    )
    temperature = st.slider(
        "temperature",
        min_value=0.0,
        max_value=2.0,
        value=0.3,
        step=0.1,
    )

    if st.button("清空对话", icon=":material/restart_alt:", width="stretch"):
        st.session_state.messages = [
            {
                "id": uuid.uuid4().hex,
                "role": "assistant",
                "content": WELCOME_MESSAGE,
                "sources": [],
            }
        ]
        st.rerun()

    if st.button("重新加载知识库", icon=":material/refresh:", width="stretch"):
        try:
            resp = requests.post(f"{API_BASE}/api/rag/reload", timeout=180)
            payload = resp.json()
            if resp.status_code == 200 and payload.get("code") == 0:
                loaded = (payload.get("data") or {}).get("loaded", 0)
                st.success(f"知识库已重新加载：{loaded} 条")
            else:
                st.error(f"重载失败: {payload.get('msg') or resp.status_code}")
        except Exception as e:
            st.error(f"重载失败: {e}")

    st.markdown("---")
    st.markdown("### 示例提问")
    examples = [
        "智核科技的保修政策是什么？",
        "会员有哪些等级和优惠？",
        "怎么退货？",
        "发货要多久？",
    ]
    for ex in examples:
        if st.button(ex, key=f"ex_{ex}", width="stretch"):
            st.session_state.pending_prompt = ex
            st.rerun()

    st.markdown("---")
    st.markdown("### 系统状态")
    try:
        resp = requests.get(f"{API_BASE}/health", timeout=2)
        if resp.status_code == 200:
            st.success("后端服务正常")
        else:
            st.error(f"后端异常: {resp.status_code}")
    except Exception:
        st.error("后端服务未启动")

    try:
        resp = requests.get(f"{API_BASE}/api/rag/status", timeout=3)
        payload = resp.json()
        if resp.status_code == 200 and payload.get("code") == 0:
            data = payload.get("data") or {}
            st.caption(
                f"知识库：{data.get('document_count', 0)} 条知识 / "
                f"{data.get('source_count', 0)} 个来源"
            )
            sources = data.get("sources") or {}
            if sources:
                st.markdown(
                    "\n".join(f"- 《{name}》 {count} 条" for name, count in sources.items())
                )
        else:
            st.warning("RAG 服务未就绪")
    except Exception:
        st.caption("RAG 知识库状态暂不可用")


# ---------- 显示历史消息 ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        render_sources(message.get("sources") or [])


# ---------- 聊天输入 ----------
prompt = st.chat_input("请输入您的问题...", submit_mode="disable")
if not prompt:
    prompt = st.session_state.pop("pending_prompt", None)

if prompt:
    # 添加并显示用户消息
    st.session_state.messages.append(
        {"id": uuid.uuid4().hex, "role": "user", "content": prompt}
    )
    with st.chat_message("user"):
        st.markdown(prompt)

    # 调用 RAG 流式 API
    with st.chat_message("assistant"):
        response_container = st.empty()
        full_response = ""
        sources = []

        try:
            response = requests.post(
                f"{API_BASE}/api/rag/stream",
                json={
                    "question": prompt,
                    "top_k": top_k,
                    "temperature": temperature,
                },
                stream=True,
                timeout=120,
            )

            if response.status_code == 200:
                for line in response.iter_lines():
                    if not line:
                        continue
                    line_str = line.decode("utf-8", errors="ignore")
                    if not line_str.startswith("data: "):
                        continue
                    data_str = line_str[6:]
                    try:
                        data = json.loads(data_str)
                    except json.JSONDecodeError:
                        continue

                    content = data.get("content", "")
                    if content == "[DONE]" or data.get("done") is True:
                        sources = data.get("sources") or []
                        break

                    full_response += content
                    response_container.markdown(full_response + "▌")

                response_container.markdown(full_response or "（空响应）")
                render_sources(sources)
            else:
                full_response = f"请求失败: HTTP {response.status_code}"
                response_container.error(full_response)

        except Exception as e:
            full_response = f"连接失败: {e}"
            response_container.error(full_response)

        if full_response:
            st.session_state.messages.append(
                {
                    "id": uuid.uuid4().hex,
                    "role": "assistant",
                    "content": full_response,
                    "sources": sources,
                }
            )
