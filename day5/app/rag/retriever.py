"""
检索器：根据问题检索最相关的文档
"""
from typing import List, Dict
from .embeddings import EmbeddingModel
from .knowledge_base import KnowledgeBase


class Retriever:
    """检索器"""

    def __init__(self, embedding_model: EmbeddingModel, knowledge_base: KnowledgeBase):
        self.embed_model = embedding_model
        self.kb = knowledge_base

    def build_index(self):
        """构建索引：向量化所有文档"""
        docs = self.kb.get_all()
        if docs:
            embeddings = self.embed_model.encode(docs)
            self.kb.set_embeddings(embeddings)

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """检索最相关的k条文档"""
        # 1. 查转向量
        query_vec = self.embed_model.encode_one(query)
        # 2. 取出知识库的所有向量
        kb_vecs = self.kb.embeddings
        # 3. 逐个计算相似度
        similarities = []
        for i, kb_vec in enumerate(kb_vecs):
            sim = self.embed_model.similarity(query_vec, kb_vec)
            similarities.append((i, sim))
        # 4. 按相似度从高到低排序
        similarities.sort(key=lambda x: x[1], reverse=True)

        # 5. 取 top_k 条，组装结果
        results = []
        for i, sim in similarities[:top_k]:
            results.append({
                "text": self.kb.documents[i],
                "source": self.kb.sources[i] if i < len(self.kb.sources) else "未知来源",
                "similarity": sim
            })
        return results