from abc import ABC, abstractmethod


class BaseLLM(ABC):
    """大模型抽象基类"""

    @abstractmethod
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
        pass