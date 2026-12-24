from typing import Iterator, List

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

from app.config import config
from app.core.conversation import ConversationManager
from app.prompts.system_prompts import SYSTEM_PROMPT


class TicketInfo(BaseModel):
    """客服工单结构化字段"""
    intent: str = Field(..., description="用户意图，如查订单、产品咨询、退换货、转人工、其他")
    emotion: str = Field(..., description="用户情绪，如平静、着急、不满、满意")
    order_id: str | None = Field(None, description="订单号，没有则为空")


class LangChainChatService:
    """
    LangChain 版对话服务：
    - ChatOpenAI 指向 DeepSeek
    - ChatPromptTemplate + MessagesPlaceholder 组装历史
    - LCEL 组装 prompt | llm | StrOutputParser
    - 与 ConversationManager 共享 session 历史
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        conversation_manager: ConversationManager,
        temperature: float = config.DEFAULT_TEMPERATURE,
    ):
        # 保存对话历史管理器，按 session_id 隔离会话
        self.conversation_manager = conversation_manager

        # ChatOpenAI 指向兼容 OpenAI 接口的 DeepSeek
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
        )

        # 提示模板：
        # system 固定系统提示
        # MessagesPlaceholder("history") 插入历史消息列表，不能写成 {history}
        # human 接收当前用户问题
        self.prompt = ChatPromptTemplate.from_messages([
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder("history"),
            ("human", "{question}"),
        ])

        # 把模型输出的 AIMessage 解析成字符串
        self.parser = StrOutputParser()

        # 结构化抽取链：按 TicketInfo 输出
        self.extract_prompt = ChatPromptTemplate.from_messages([
            ("system", "你是客服信息抽取助手，请从用户文本中提取工单字段。无法确定的字段返回空值。"),
            ("human", "{text}"),
        ])
        self.extract_chain = self.extract_prompt | self.llm.with_structured_output(TicketInfo)

    @staticmethod
    def to_lc_messages(history: List[dict]):
        """把 ConversationManager 的字典历史转成 LangChain 消息对象"""
        result = []
        for msg in history:
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "user":
                result.append(HumanMessage(content=content))
            elif role == "assistant":
                result.append(AIMessage(content=content))
        return result

    def _build_chain(self, temperature: float | None = None):
        llm = self.llm.bind(temperature=temperature) if temperature is not None else self.llm
        return self.prompt | llm | self.parser

    def chat(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
    ) -> str:
        """同步对话：返回完整回复字符串"""
        # 1. 先取历史，不包含当前消息，避免当前问题重复
        history = self.conversation_manager.get_history(session_id)
        lc_history = self.to_lc_messages(history)

        # 2. 组装链：prompt | llm | parser
        chain = self._build_chain(temperature)

        # 3. 调用链：chain.invoke 传字典，返回字符串
        reply = chain.invoke({
            "history": lc_history,
            "question": message,
        })

        # 4. 保存用户消息和助手回复
        self.conversation_manager.add_message(session_id, "user", message)
        self.conversation_manager.add_message(session_id, "assistant", reply)

        return reply

    def stream_chat(
        self,
        session_id: str,
        message: str,
        temperature: float | None = None,
    ) -> Iterator[str]:
        """流式对话：逐块 yield 字符串"""
        # 1. 先取历史
        history = self.conversation_manager.get_history(session_id)
        lc_history = self.to_lc_messages(history)

        # 2. 组装链
        chain = self._build_chain(temperature)

        # 3. 流式输出：chain.stream 逐块返回字符串
        full_reply = ""
        for chunk in chain.stream({
            "history": lc_history,
            "question": message,
        }):
            if chunk:
                full_reply += chunk
                yield chunk

        # 4. 生成结束后再保存，避免异常时写入半截回复
        self.conversation_manager.add_message(session_id, "user", message)
        self.conversation_manager.add_message(session_id, "assistant", full_reply)

    def extract(self, text: str) -> dict:
        """结构化抽取：返回 TicketInfo 字典"""
        result = self.extract_chain.invoke({"text": text})
        # with_structured_output 可能返回 Pydantic 模型或 dict（取决于版本）
        if isinstance(result, BaseModel):
            return result.model_dump()
        return dict(result)
