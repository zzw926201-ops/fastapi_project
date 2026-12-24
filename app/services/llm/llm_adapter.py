from openai import OpenAI
from .base import BaseLLM


class LLMAdapter(BaseLLM):
    """
        通用 LLM 适配器，支持任意兼容 OpenAI 接口的模型服务商
        （如 DeepSeek、阿里云百炼、通义千问、OpenAI 等）
    """
    def __init__(self, api_key: str, base_url: str, model: str = "deepseek-flash"):
        self.model = model
        self.client = OpenAI(
            api_key=api_key,  # 从参数传入（解耦更彻底）
            base_url=base_url  # 从参数传入，不再依赖环境变量
        )

    def chat(self, messages: list, stream: bool = False, **kwargs):
        """
        同步对话接口

        Args:
            messages: 对话消息列表 [{"role": "user", "content": "你好"}]
            stream: 是否流式输出
            **kwargs: 其他参数（temperature等）

        Returns:
            模型响应对象（与 OpenAI 格式一致，包含 choices 属性）
        """
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            stream=stream,
            **kwargs
        )
        return response