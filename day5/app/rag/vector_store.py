"""
Chroma 向量数据库封装（BGE-small 版）

对应 day06 文档：把知识库文档向量化并持久化到 Chroma，
支持按集合管理、用 metadata 记录来源、相似度检索与增删查。
"""
from typing import Dict, List, Optional

import chromadb
from chromadb.utils import embedding_functions

from app.config import config


class VectorStore:
    """Chroma 向量数据库（使用 BGE-small 模型）"""

    def __init__(
        self,
        collection_name: Optional[str] = None,
        persist_dir: Optional[str] = None,
    ):
        """
        初始化向量数据库

        Args:
            collection_name: 集合名称，默认读取 config.CHROMA_COLLECTION_NAME
            persist_dir: 持久化目录，默认读取 config.CHROMA_DB_DIR
        """
        self.collection_name = collection_name or config.CHROMA_COLLECTION_NAME
        self.persist_dir = persist_dir or config.CHROMA_DB_DIR

        # 1. 持久化客户端（重启后数据不丢）
        self.client = chromadb.PersistentClient(path=self.persist_dir)

        # 2. 创建 BGE 向量函数（从 config 读取模型名）
        self.bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL,
            normalize_embeddings=True,
        )

        # 3. 获取或创建集合（绑定 BGE 模型，默认使用 cosine 距离）
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.bge_embedding,
        )
        print(f"✅ Chroma集合就绪：{self.collection_name}（{self.collection.count()} 条）")

    def add_documents(
        self,
        documents: List[str],
        metadatas: Optional[List[Dict]] = None,
        ids: Optional[List[str]] = None,
    ) -> int:
        """
        添加文档到向量库（Chroma 自动向量化）

        Args:
            documents: 文本列表
            metadatas: 元数据列表（可选），用于记录 source / type / chunk_id 等
            ids: 文档 ID 列表（可选），不传则自动生成
        """
        if not documents:
            return 0
        if metadatas is not None and len(metadatas) != len(documents):
            raise ValueError("metadatas 长度必须与 documents 一致")

        if ids is None:
            existing_ids = set(self.collection.get()["ids"])
            next_idx = len(existing_ids)
            ids = []
            for _ in range(len(documents)):
                while f"doc_{next_idx}" in existing_ids:
                    next_idx += 1
                ids.append(f"doc_{next_idx}")
                existing_ids.add(f"doc_{next_idx}")
                next_idx += 1
        elif len(ids) != len(documents):
            raise ValueError("ids 长度必须与 documents 一致")

        self.collection.add(
            documents=documents,
            ids=ids,
            metadatas=metadatas,
        )
        print(f"✅ 已添加 {len(documents)} 条到Chroma")
        return len(documents)

    def search(
        self,
        query: str,
        top_k: int = 3,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """
        检索最相似的 top_k 条

        Args:
            query: 查询文本
            top_k: 返回条数
            where: metadata 过滤条件，例如 {"source": "faq"}

        Returns:
            [{"text": "...", "distance": 0.2, "id": "...", "metadata": {...}}]
        """
        total = self.collection.count()
        if total == 0:
            return []

        n_results = max(1, min(top_k, total))
        kwargs = {"query_texts": [query], "n_results": n_results}
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        documents = (results.get("documents") or [[]])[0] or []
        distances = (results.get("distances") or [[]])[0] or []
        ids = (results.get("ids") or [[]])[0] or []
        metadatas = (results.get("metadatas") or [[]])[0] or []

        output = []
        for i in range(len(documents)):
            output.append(
                {
                    "text": documents[i],
                    "distance": float(distances[i]) if i < len(distances) else 0.0,
                    "id": ids[i] if i < len(ids) else f"result_{i}",
                    "metadata": metadatas[i] if i < len(metadatas) and metadatas[i] else {},
                }
            )
        return output

    def get_all(self) -> List[str]:
        """获取所有文档"""
        data = self.collection.get(include=["documents"])
        return data.get("documents") or []

    def get_metadatas(self) -> List[Dict]:
        """获取所有文档的 metadata（用于统计来源）"""
        data = self.collection.get(include=["metadatas"])
        return [m or {} for m in (data.get("metadatas") or [])]

    def delete(self, ids: List[str]):
        """按 ID 删除文档"""
        if ids:
            self.collection.delete(ids=ids)

    def delete_by_source(self, source: str) -> int:
        """按 metadata.source 删除某个来源的文档"""
        data = self.collection.get(where={"source": source}, include=[])
        ids = data.get("ids") or []
        if ids:
            self.collection.delete(ids=ids)
        return len(ids)

    def clear(self):
        """清空集合"""
        all_ids = self.collection.get()["ids"]
        if all_ids:
            self.collection.delete(ids=all_ids)
            print(f"✅ 已清空 {len(all_ids)} 条")

    def count(self) -> int:
        """获取文档数量"""
        return self.collection.count()
