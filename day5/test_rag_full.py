"""
完整 RAG 流程测试：加载知识库 → 存入 Chroma → 检索（带 metadata）

对应 day06 文档 test_rag_full.py + 练习2（metadata 返回）。

运行：
    cd F:\my_fastapi_project\day5
    ..\venv\Scripts\python.exe test_rag_full.py
"""
import sys
from pathlib import Path

DAY5_ROOT = Path(__file__).resolve().parent
if str(DAY5_ROOT) not in sys.path:
    sys.path.insert(0, str(DAY5_ROOT))

from app.config import config
from app.rag.knowledge_base import KnowledgeBase
from app.rag.vector_store import VectorStore

# 1. 从知识库目录加载文档
print("=" * 70)
print("1. 加载知识库")
print("=" * 70)
kb = KnowledgeBase()
kb.load_from_directory()
print(f"共加载 {kb.size()} 条知识")

# 2. 存入 Chroma（清空旧集合 → 批量写入 → 记录来源 metadata）
print("\n" + "=" * 70)
print("2. 存入 Chroma 向量库")
print("=" * 70)
vs = VectorStore(collection_name=config.CHROMA_COLLECTION_NAME)
vs.clear()

docs = kb.get_all()
sources = kb.get_sources()
metadatas = [
    {"source": source, "type": "kb", "chunk_id": i}
    for i, source in enumerate(sources)
]
vs.add_documents(docs, metadatas=metadatas)
print(f"Chroma 集合 {config.CHROMA_COLLECTION_NAME} 当前 {vs.count()} 条")

# 3. 检索测试
print("\n" + "=" * 70)
print("3. 检索测试（带 metadata）")
print("=" * 70)

queries = ["怎么退货？", "会员有什么优惠？", "发货多久到？", "怎么联系客服？", "智核科技的公司简介"]

for query in queries:
    print(f"\n🔍 查询：{query}")
    results = vs.search(query, top_k=2)
    for i, r in enumerate(results, 1):
        metadata = r["metadata"]
        print(
            f"  [{i}] (距离 {r['distance']:.3f}) "
            f"[来源：《{metadata.get('source', '未知')}》] "
            f"{r['text'][:60]}"
        )
        print(f"      metadata={metadata}")

# 4. metadata 过滤示例（只看某个来源）
print("\n" + "=" * 70)
print("4. metadata 过滤示例")
print("=" * 70)
first_source = sources[0] if sources else None
if first_source:
    filtered = vs.search("怎么退货？", top_k=2, where={"source": first_source})
    print(f"只看来源《{first_source}》的检索结果：")
    for r in filtered:
        print(f"  - {r['text'][:50]}")
