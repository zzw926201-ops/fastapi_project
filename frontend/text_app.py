"""Streamlit 基础组件演示（文本输入、按钮、滑块）。

运行：streamlit run frontend/text_app.py
"""
import streamlit as st

st.set_page_config(page_title="Streamlit 基础组件", page_icon="🚀", layout="centered")

st.title("🚀 你好，Streamlit！")
st.write("这是一个 Streamlit 基础组件演示页面")

name = st.text_input("请输入你的名字")
if st.button("打招呼"):
    if name:
        st.success(f"你好，{name}！欢迎来到 Streamlit 世界！")
    else:
        st.warning("请先输入名字")

value = st.slider("选择一个数字", 0, 100, 50)
st.write(f"你选了：{value}")
