"""
Embedding模型封装
所有配置走 config.py
"""
from app.config import config  # ⚠️ 必须最先导入！在 sentence_transformers 之前设置 HF_ENDPOINT
from sentence_transformers import SentenceTransformer
import numpy as np


class EmbeddingModel:
    """Embedding模型封装类（支持BGE指令前缀）"""

    # BGE 查询指令前缀
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        print(f"正在加载Embedding模型：{self.model_name}")
        self.model = SentenceTransformer(self.model_name)   #联网下载模型
        print("模型加载完成！")

    def encode(self, texts, is_query: bool = False):
        """
        将文本列表向量化

        Args:
            texts: 文本列表
            is_query: 是否为查询（查询需要加指令前缀），False为普通文档
        """
        # 兼容：传单个字符串也转成列表
        if isinstance(texts, str):
            texts = [texts]

        # 如果是查询，加指令前缀
        if is_query:
            texts = [self.QUERY_INSTRUCTION + t for t in texts]

        # BGE 真正让模型干活：文本 → 向量 输出的向量会被归一化（长度变成 1
        return self.model.encode(texts, normalize_embeddings=True)

    def encode_one(self, text: str, is_query: bool = False):
        """将单条文本向量化"""
        return self.encode([text], is_query=is_query)[0]

    def similarity(self, a, b) -> float:
        """计算两个向量的余弦相似度（向量已归一化，直接点积）"""
        return float(np.dot(a, b))