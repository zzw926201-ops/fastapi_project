from typing import List, Dict, Optional


class ConversationManager:
    """
    对话历史管理器
    支持多Session隔离，每个用户有独立的对话历史
    """

    def __init__(self, max_history: int = 3):
        """
        初始化

        Args:
            max_history: 最大对话轮数（user+assistant对）
        """
        self.sessions: Dict[str, List[Dict[str, str]]] = {}
        self.max_history = max_history

    def get_or_create_session(self, session_id: str) -> List[Dict[str, str]]:
        """获取或创建会话"""
        if session_id not in self.sessions:
            self.sessions[session_id] = []
        return self.sessions[session_id]

    def add_message(self, session_id: str, role: str, content: str):
        """
        添加消息到会话

        Args:
            session_id: 会话ID
            role: user / assistant / system / tool
            content: 消息内容
        """
        history = self.get_or_create_session(session_id)
        history.append({"role": role, "content": content})

        # 限制历史长度（保留最近N轮对话）
        # 每轮包含 user + assistant，所以上限是 max_history * 2
        if len(history) > self.max_history * 2:
            self.sessions[session_id] = history[-self.max_history * 2:]

    def get_history(self, session_id: str) -> List[Dict[str, str]]:
        """获取会话历史"""
        return self.get_or_create_session(session_id)

    def clear_session(self, session_id: str):
        """清空会话，保留session_id"""
        if session_id in self.sessions:
            self.sessions[session_id] = []

    def delete_session(self, session_id: str):
        """删除整个会话,连session_id一起删除"""
        if session_id in self.sessions:
            del self.sessions[session_id]

    def get_session_count(self) -> int:
        """获取当前活跃会话数量"""
        return len(self.sessions)