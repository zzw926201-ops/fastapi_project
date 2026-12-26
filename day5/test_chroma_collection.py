"""
Chroma 集合操作测试：创建 → 获取 → 创建或获取 → 列出所有集合

运行：
    cd F:\my_fastapi_project\day5
    ..\venv\Scripts\python.exe test_chroma_collection.py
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

# 1. 创建客户端  用于测试（路径固定到 day5 目录，避免受当前工作目录影响）
client = chromadb.PersistentClient(path=str(DAY5_ROOT / "chroma_db_test"))

print("=" * 70)
print("1. 创建集合")
print("=" * 70)
try:
    collection = client.create_collection(
        name="knowledge",
        embedding_function=bge_embedding
    )
    print(f"✅ 创建成功：{collection.name}")
except Exception as e:
    print(f"❌ 创建失败（可能已存在）：{e}")

print("\n" + "=" * 70)
print("2. 获取已有集合")
print("=" * 70)
try:
    collection = client.get_collection(
        name="knowledge",
        embedding_function=bge_embedding
    )
    print(f"✅ 获取成功：{collection.name}")
except Exception as e:
    print(f"❌ 获取失败：{e}")

print("\n" + "=" * 70)
print("3. 创建或获取（推荐）")
print("=" * 70)
collection = client.get_or_create_collection(
    name="knowledge",
    embedding_function=bge_embedding
)
print(f"✅ 就绪：{collection.name}，当前 {collection.count()} 条")

# 清空旧数据，避免重复添加相同 ID 报错
old_ids = collection.get()["ids"]
if old_ids:
    collection.delete(ids=old_ids)

# 添加一些数据，方便后续查看
collection.add(
    documents=["测试文档1", "测试文档2"],
    ids=["1", "2"]
)
print(f"   添加2条测试数据")

print("\n" + "=" * 70)
print("4. 列出所有集合")
print("=" * 70)
collections = client.list_collections()
print(f"当前共有 {len(collections)} 个集合：")
for col in collections:
    print(f"  - {col.name}（{col.count()} 条）")

# print("\n" + "=" * 70)
# print("5. 删除集合")
# print("=" * 70)
# try:
#     client.delete_collection(name="knowledge")
#     print(f"✅ 已删除集合：knowledge")
# except Exception as e:
#     print(f"❌ 删除失败：{e}")
