from openai import OpenAI

from app.config import config
from .base import BaseLLM


class DeepSeekAdapter(BaseLLM):
    def __init__(self, api_key: str, model: str = "deepseek-chat"):
        self.model = model
        self.client = OpenAI(
            api_key=api_key,
            base_url=config.BASE_URL
        )

    def chat(self, messages: list, stream: bool = False, **kwargs):
        """
        同步对话接口

        Args:
            messages: 对话消息列表 [{"role": "user", "content": "你好"}]
            stream: 是否流式输出
            **kwargs: 其他参数（temperature等）

        Returns:
            模型响应对象
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=stream,
            **kwargs
        )
        return response