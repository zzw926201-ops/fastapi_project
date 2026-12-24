"""对话界面演示：st.chat_message + st.chat_input + session_state（本地模拟回复）。

运行：streamlit run frontend/07_chat.py
"""
import random
import time

import streamlit as st

st.set_page_config(page_title="对话界面", page_icon="💬")

st.title("💬 对话界面")
st.caption("使用 st.chat_message + st.chat_input")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    if st.button("清空对话", icon=":material/delete:", width="stretch"):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if prompt := st.chat_input("请输入你的消息..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        reply = random.choice([
            "你好！很高兴为你服务！",
            "收到你的消息了，我来帮你处理。",
            "请问还有什么我可以帮你的吗？",
        ])
        for char in reply:
            full_response += char
            placeholder.markdown(full_response + "▌")
            time.sleep(0.03)
        placeholder.markdown(full_response)

    st.session_state.messages.append({"role": "assistant", "content": reply})
