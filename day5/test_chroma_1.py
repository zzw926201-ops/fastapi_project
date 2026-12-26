"""
Chroma 第一个示例：创建集合 → 添加文档（自动向量化）→ 查询

运行：
    cd F:\my_fastapi_project\day5
    ..\venv\Scripts\python.exe test_chroma_1.py
"""
import sys
from pathlib import Path

DAY5_ROOT = Path(__file__).resolve().parent
if str(DAY5_ROOT) not in sys.path:
    sys.path.insert(0, str(DAY5_ROOT))

import chromadb
from chromadb.utils import embedding_functions
from app.config import config

# 注意使用 BGE 模型进行向量化！！！
bge_embedding = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name=config.EMBEDDING_MODEL
)

# 1. 创建客户端（持久化到硬盘）
client = chromadb.PersistentClient(path=config.CHROMA_DB_DIR)

# 2. 获取或创建集合（使用 BGE embedding）
collection = client.get_or_create_collection(
    name="my_knowledge",
    embedding_function=bge_embedding,  # 绑定模型
)

# 清空旧数据，保证脚本可以重复运行
old_ids = collection.get()["ids"]
if old_ids:
    collection.delete(ids=old_ids)

# 3. 添加文档（Chroma自动向量化）
collection.add(
    documents=[
        "退货政策：购买后7天内可以无理由退货。",
        "换货政策：购买15天内可以换货。",
        "发货时间：正常情况下24小时内发货。",
        "会员权益：会员享受9折优惠。",
        "客服电话：400-123-4567。",
    ],
    ids=["1", "2", "3", "4", "5"]
)

print(f"✅ 已添加 {collection.count()} 条")

# 4. 查询（Chroma自动向量化问题）
results = collection.query(
    query_texts=["怎么退货？"],
    n_results=2
)

# 5. 显示结果
print(f"\n🔍 查询：怎么退货？")
print("-" * 70)
for i, doc in enumerate(results['documents'][0], 1):
    distance = results['distances'][0][i-1]
    print(f"  [{i}] (距离 {distance:.3f}) {doc}")
