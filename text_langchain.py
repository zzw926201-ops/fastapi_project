"""最简 LangChain 调用示例（ChatOpenAI 指向 DeepSeek）。

运行：python text_langchain.py
"""
from langchain_openai import ChatOpenAI

from app.config import config


def text_langchain():
    llm = ChatOpenAI(
        api_key=config.DEEPSEEK_API_KEY,
        base_url=config.BASE_URL,
        model=config.DEEPSEEK_MODEL,
        temperature=0.7,
    )
    response = llm.invoke("你好，请简单介绍一下你自己")
    print(response.content)


if __name__ == "__main__":
    text_langchain()
