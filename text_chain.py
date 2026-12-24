"""LangChain LCEL 链示例：prompt | llm | StrOutputParser。

运行：python text_chain.py
"""
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from app.config import config
from app.prompts.system_prompts import SYSTEM_PROMPT

if not config.validate():
    raise SystemExit("未配置 DEEPSEEK_API_KEY")

llm = ChatOpenAI(
    api_key=config.DEEPSEEK_API_KEY,
    base_url=config.BASE_URL,
    model=config.DEEPSEEK_MODEL,
    temperature=config.DEFAULT_TEMPERATURE,
)

prompt = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])

parser = StrOutputParser()
chain = prompt | llm | parser

history = [
    HumanMessage(content="你好，我叫小明"),
    AIMessage(content="你好小明！有什么可以帮您的？"),
]

reply = chain.invoke({
    "history": history,
    "question": "我叫什么名字？",
})

print(reply)
