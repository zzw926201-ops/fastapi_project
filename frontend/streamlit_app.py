import json
import sys
import uuid
from pathlib import Path

import requests
import streamlit as st

# 兼容两种启动方式：
# 1) 在 day4 目录运行：streamlit run frontend\streamlit_app.py
# 2) 在 frontend 目录运行：streamlit run streamlit_app.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import config
from app.prompts.system_prompts import WELCOME_MESSAGE

# ---------- 页面配置 ----------
st.set_page_config(
    page_title="智能客服系统",
    page_icon="💬",
    layout="centered",
)

API_BASE = f"http://{config.HOST}:{config.PORT}"

# ---------- 标题 ----------
st.title("智能客服系统")
st.caption("Day04 · FastAPI + LangChain + Streamlit（流式多轮对话）")

# ---------- 初始化会话状态 ----------
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"id": uuid.uuid4().hex, "role": "assistant", "content": WELCOME_MESSAGE}
    ]

if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]


# ---------- 侧边栏 ----------
with st.sidebar:
    st.markdown("### 设置")
    st.markdown(f"**会话ID**: `{st.session_state.session_id}`")
    temperature = st.slider(
        "temperature",
        min_value=0.0,
        max_value=2.0,
        value=float(config.DEFAULT_TEMPERATURE),
        step=0.1,
    )

    if st.button("重置对话", icon=":material/restart_alt:", width="stretch"):
        try:
            resp = requests.post(
                f"{API_BASE}/api/chat/reset",
                params={"session_id": st.session_state.session_id},
                timeout=10,
            )
            if resp.status_code == 200:
                st.session_state.messages = [
                    {
                        "id": uuid.uuid4().hex,
                        "role": "assistant",
                        "content": WELCOME_MESSAGE,
                    }
                ]
                st.rerun()
            else:
                st.error(f"重置失败: HTTP {resp.status_code}")
        except Exception as e:
            st.error(f"重置失败: {e}")

    st.markdown("---")
    st.markdown("### 示例提问")
    examples = [
        "你好，请介绍一下你自己",
        "我想查订单，应该提供什么信息？",
        "我买的商品有质量问题，怎么处理？",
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


# ---------- 显示历史消息 ----------
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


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

    # 调用流式API
    with st.chat_message("assistant"):
        response_container = st.empty()
        full_response = ""

        try:
            response = requests.post(
                f"{API_BASE}/api/chat/stream",
                json={
                    "message": prompt,
                    "session_id": st.session_state.session_id,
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
                        sid = data.get("session_id")
                        if sid:
                            st.session_state.session_id = sid
                        break

                    full_response += content
                    response_container.markdown(full_response + "▌")

                response_container.markdown(full_response or "（空响应）")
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
                }
            )
