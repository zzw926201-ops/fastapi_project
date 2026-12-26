"""
练习1：Chroma 基础增删查

任务：
1. 创建持久化客户端，路径用 ./chroma_db_test；
2. 绑定 BGE 模型；
3. 创建或获取集合 practice_kb；
4. 清空集合；
5. 添加 3 条文档；
6. 查询 "怎么退货？"，返回 2 条；
7. 删除其中 1 条，再次 count()（3 -> 2）。
"""
import sys
from pathlib import Path

DAY5_ROOT = Path(__file__).resolve().parent
if str(DAY5_ROOT) not in sys.path:
    sys.path.insert(0, str(DAY5_ROOT))

import chromadb
from chromadb.utils import embedding_functions
from app.config import config

# 1. 创建持久化客户端
client = chromadb.PersistentClient(path=str(DAY5_ROOT / "chroma_db_test"))

# 2. 绑定 BGE 模型
bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL
)

# 3. 创建或获取集合
collection = client.get_or_create_collection(
    name="practice_kb",
    embedding_function=bge_embedding,
)
print(f"集合就绪：{collection.name}，当前 {collection.count()} 条")
if collection.count() > 0:
    print("（以上数据来自上次运行，说明 Chroma 持久化生效）")

# 4. 清空集合
old_ids = collection.get()["ids"]
if old_ids:
    collection.delete(ids=old_ids)
print(f"清空后 count = {collection.count()}")

# 5. 添加 3 条文档
collection.add(
    documents=[
        "退货政策：7天内可无理由退货。",
        "换货政策：15天内可换货。",
        "发货时间：24小时内发货。",
    ],
    ids=["1", "2", "3"],
    metadatas=[
        {"source": "faq", "type": "return"},
        {"source": "faq", "type": "exchange"},
        {"source": "faq", "type": "shipping"},
    ],
)
print(f"添加后 count = {collection.count()}（验收：3）")

# 6. 查询 "怎么退货？"，返回 2 条
results = collection.query(
    query_texts=["怎么退货？"],
    n_results=2,
)
print("\n查询：怎么退货？")
for i, doc in enumerate(results["documents"][0]):
    distance = results["distances"][0][i]
    metadata = results["metadatas"][0][i]
    print(f"  [{i + 1}] (距离 {distance:.3f}) {doc} | metadata={metadata}")

# 7. 删除其中 1 条，再次 count()
collection.delete(ids=["3"])
print(f"\n删除 1 条后 count = {collection.count()}（验收：2）")
