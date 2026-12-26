"""
演示：一个客户端创建多个集合

运行：
    cd F:\my_fastapi_project\day5
    ..\venv\Scripts\python.exe test_chroma_multi_collections.py
"""
import sys
from pathlib import Path

DAY5_ROOT = Path(__file__).resolve().parent
if str(DAY5_ROOT) not in sys.path:
    sys.path.insert(0, str(DAY5_ROOT))

import chromadb
from chromadb.utils import embedding_functions
from app.config import config

# 使用 BGE 模型进行向量化
bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL
)


# 1. 创建客户端（一个）
client = chromadb.PersistentClient(path=str(DAY5_ROOT / "chroma_db_test"))

# 2. 创建多个集合
col1 = client.get_or_create_collection(name="company", embedding_function=bge_embedding)
col2 = client.get_or_create_collection(name="knowledge", embedding_function=bge_embedding)
col3 = client.get_or_create_collection(name="products", embedding_function=bge_embedding)
col4 = client.get_or_create_collection(name="orders", embedding_function=bge_embedding)

# 3. 分别操作（先清空旧数据，避免重复运行时报 ID 冲突）
for col in (col1, col2, col3, col4):
    old_ids = col.get()["ids"]
    if old_ids:
        col.delete(ids=old_ids)

col1.add(documents=["公司1"], ids=["1"])
col2.add(documents=["知识2"], ids=["1"])
col3.add(documents=["产品1"], ids=["1"])
col4.add(documents=["订单1"], ids=["1"])

# 4. 查看结果
print(f"company: {col1.count()} 条")
print(f"knowledge: {col2.count()} 条")
print(f"products: {col3.count()} 条")
print(f"orders: {col4.count()} 条")

# 5. 列出所有集合
print("\n所有集合：")
for col in client.list_collections():
    print(f"  - {col.name}（{col.count()} 条）")
