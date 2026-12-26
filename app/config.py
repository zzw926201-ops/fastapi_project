# app/config.py
import os
from pathlib import Path

from dotenv import load_dotenv

# 统一加载项目根目录的 .env 文件中的环境变量
PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")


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

    @classmethod
    def validate(cls) -> bool:
        """验证必要的配置是否已设置"""
        if not cls.DEEPSEEK_API_KEY:
            print("⚠️ 警告：DEEPSEEK_API_KEY 未设置，请检查 .env")
            return False
        return True


# 创建全局配置实例
config = Config()
