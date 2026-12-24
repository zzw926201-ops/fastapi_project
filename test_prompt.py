"""提示词调试脚本：ChatPromptTemplate + MessagesPlaceholder。

运行：python test_prompt.py
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from app.config import config
from app.prompts.system_prompts import SYSTEM_PROMPT

if not config.validate():
    raise SystemExit("未配置 DEEPSEEK_API_KEY，请检查 .env")

llm = ChatOpenAI(
    api_key=config.DEEPSEEK_API_KEY,
    base_url=config.BASE_URL,
    model=config.DEEPSEEK_MODEL,
    temperature=config.DEFAULT_TEMPERATURE,
)

history = [
    HumanMessage(content="你好，我叫小明"),
    AIMessage(content="你好小明！有什么可以帮您的？"),
]

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

messages = prompt.format_messages(
    history=history,
    question="我叫什么名字？",
)

print("=" * 60)
print("1. 最终发给模型的消息：")
for i, msg in enumerate(messages):
    print(f"[{i}] role={msg.type}, content={msg.content}")

print("=" * 60)
print("2. 调用模型：")
response = llm.invoke(messages)
print("回复：", response.content)
print("=" * 60)
