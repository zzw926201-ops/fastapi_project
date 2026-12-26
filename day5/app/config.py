# app/config.py
import os
from pathlib import Path

from dotenv import load_dotenv

# 统一加载项目根目录的 .env 文件中的环境变量
PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_project_path(value: str) -> str:
    """相对路径按项目根目录解析，绝对路径原样返回"""
    path = Path(value)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return str(path.resolve())


def _resolve_knowledge_base_dir(value: str) -> str:
    """知识库路径解析：相对路径按项目根目录解析，绝对路径原样返回"""
    return _resolve_project_path(value)


class Config:
    """应用配置 - 集中管理所有配置项"""

    # ==========================================
    # 大模型配置
    # ==========================================
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    # 兼容 BASE_URL / DEEPSEEK_BASE_URL 两种命名
    BASE_URL = (
        os.getenv("BASE_URL")
        or os.getenv("DEEPSEEK_BASE_URL")
        or "https://api.deepseek.com/v1"
    )

    # ==========================================
    # 服务器配置
    # ==========================================
    HOST = os.getenv("HOST", "127.0.0.1")
    PORT = int(os.getenv("PORT", 8000))

    # ==========================================
    # 对话配置
    # ==========================================
    MAX_HISTORY = int(os.getenv("MAX_HISTORY", 20))
    DEFAULT_TEMPERATURE = float(os.getenv("DEFAULT_TEMPERATURE", 0.7))

    # ==========================================
    # RAG / 知识库配置
    # ==========================================
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    KNOWLEDGE_BASE_DIR = _resolve_knowledge_base_dir(
        os.getenv("KNOWLEDGE_BASE_DIR") or "day5/app/knowledge_base"
    )
    # Chroma 向量数据库持久化目录与集合名
    CHROMA_DB_DIR = _resolve_project_path(
        os.getenv("CHROMA_DB_DIR") or "day5/chroma_db"
    )
    CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "knowledge")
    RAG_TOP_K = int(os.getenv("RAG_TOP_K", 3))
    # 当知识库最高相似度低于该阈值时，触发联网搜索兜底
    RAG_WEB_FALLBACK_THRESHOLD = float(os.getenv("RAG_WEB_FALLBACK_THRESHOLD", "0.45"))

    # ==========================================
    # 联网搜索兜底（知识库未命中时）
    # ==========================================
    WEB_SEARCH_ENABLED = os.getenv("WEB_SEARCH_ENABLED", "true").lower() == "true"
    WEB_SEARCH_PROVIDER = os.getenv("WEB_SEARCH_PROVIDER", "ddgs")
    WEB_SEARCH_TOP_K = int(os.getenv("WEB_SEARCH_TOP_K", "3"))
    WEB_SEARCH_MAX_RESULTS = int(os.getenv("WEB_SEARCH_MAX_RESULTS", "5"))
    WEB_SEARCH_REGION = os.getenv("WEB_SEARCH_REGION", "wt-wt")

    # ==========================================
    # 验证配置
    # ==========================================
    @classmethod
    def validate(cls) -> bool:
        """验证必要的配置是否已设置"""
        if not cls.DEEPSEEK_API_KEY:
            print("⚠️ 警告：DEEPSEEK_API_KEY 未设置")
            return False
        return True


# 创建全局配置实例
config = Config()
