"""
Demo 1：Embedding基础
"""
from app.rag.embeddings import EmbeddingModel

# 1. 加载模型
model = EmbeddingModel()

# 2. 准备文本
texts = [
    "苹果是一种水果",
    "香蕉也是一种水果",
    "汽车是交通工具",
    "退换货需要提供订单号",
    "订单状态可以在官网查询",
]

# 3. 向量化
embeddings = model.encode(texts)
print(f"向量维度：{embeddings.shape}")

# 4. 输出相似度矩阵
print("\n相似度矩阵：")
print(" " * 8, end="")
for i in range(len(texts)):
    print(f"  文本{i+1}", end="")
print()

for i in range(len(texts)):
    print(f"文本{i+1}: ", end="")
    for j in range(len(texts)):
        sim = model.similarity(embeddings[i], embeddings[j])
        print(f"  {sim:.2f} ", end="")
    print()