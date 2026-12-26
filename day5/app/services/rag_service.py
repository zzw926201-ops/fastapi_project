from collections import Counter
from typing import Iterator, List, Dict, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from app.config import config
from app.prompts.system_prompts import SYSTEM_PROMPT
from app.rag.knowledge_base import KnowledgeBase
from app.rag.vector_store import VectorStore
from app.services.web_search_service import WebSearchService


class RagService:
    """
    RAG 服务：
    - KnowledgeBase 负责从目录加载知识库文件并记录来源
    - VectorStore（Chroma）负责向量化、持久化存储与相似度检索
    - ChatOpenAI + Prompt 负责基于检索结果生成回答
    - WebSearchService 在知识库未命中时做联网兜底（可配置）
    """

    def __init__(
        self,
        api_key: str,
        base_url: str,
        model: str,
        kb_dir: str | None = None,
        embedding_model_name: str | None = None,
        collection_name: str | None = None,
        temperature: float = config.DEFAULT_TEMPERATURE,
        web_search_enabled: bool | None = None,
        web_search_provider: str | None = None,
        web_search_top_k: int | None = None,
        web_fallback_threshold: float | None = None,
    ):
        self.kb_dir = kb_dir or config.KNOWLEDGE_BASE_DIR
        self.embedding_model_name = embedding_model_name or config.EMBEDDING_MODEL
        self.web_fallback_threshold = (
            config.RAG_WEB_FALLBACK_THRESHOLD
            if web_fallback_threshold is None
            else web_fallback_threshold
        )
        self.web_search_top_k = web_search_top_k or config.WEB_SEARCH_TOP_K

        # 大模型：与 LangChainChatService 保持同一套 DeepSeek/OpenAI 兼容配置
        self.llm = ChatOpenAI(
            api_key=api_key,
            base_url=base_url,
            model=model,
            temperature=temperature,
        )

        # Chroma 向量数据库（持久化，重启后不用重新向量化）
        self.vector_store = VectorStore(collection_name=collection_name)
        # 仅在需要同步知识库目录时使用（加载 txt/md/docx/pdf）
        self.knowledge_base = KnowledgeBase(kb_dir=self.kb_dir)

        # 联网搜索兜底（仅在知识库未命中时触发）
        self.web_search = WebSearchService(
            enabled=config.WEB_SEARCH_ENABLED if web_search_enabled is None else web_search_enabled,
            provider=web_search_provider or config.WEB_SEARCH_PROVIDER,
            max_results=config.WEB_SEARCH_MAX_RESULTS,
            region=config.WEB_SEARCH_REGION,
        )

        # RAG Prompt：显式注入 system prompt + context + question
        self.prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    SYSTEM_PROMPT
                    + "\n\n## 参考资料使用规则\n"
                    + "1. 优先依据【知识库资料】回答；知识库命中时以知识库为准。\n"
                    + "2. 当提供【联网搜索资料】时，说明知识库未收录并基于联网资料谨慎回答；只使用与问题相关的内容，不编造。\n"
                    + "3. 若知识库和联网资料都不足以支持结论，明确说明不确定并建议用户联系人工或提供更多信息。\n"
                    + "4. 回答必须限定在优品商城智能客服工作范围（商品/订单/物流/售后/账户/投诉等）；无关问题礼貌拒绝。\n"
                    + "5. 不要输出“根据参考资料”之类的机械前缀；如使用联网资料，可自然说明“知识库未收录，我已联网查询到以下公开信息”。",
                ),
                (
                    "human",
                    "参考资料：\n{context}\n\n用户问题：{question}\n\n请给出准确、简洁的回答：",
                ),
            ]
        )

        self.chain = self.prompt | self.llm | StrOutputParser()
        self._index_ready = False

    def reload_knowledge_base(self) -> int:
        """重新读取知识库目录，并清空/重建 Chroma 向量集合"""
        self.knowledge_base = KnowledgeBase(kb_dir=self.kb_dir)
        count = self.knowledge_base.load_from_directory()

        self.vector_store.clear()
        documents = self.knowledge_base.get_all()
        if documents:
            sources = self.knowledge_base.get_sources()
            metadatas = [
                {"source": source, "type": "kb", "chunk_id": i}
                for i, source in enumerate(sources)
            ]
            self.vector_store.add_documents(documents, metadatas=metadatas)

        self._index_ready = self.vector_store.count() > 0
        print(f"📚 知识库已同步到 Chroma：{self.vector_store.count()} 条")
        return count

    def ensure_ready(self) -> None:
        """首次使用时：Chroma 已有数据则直接复用，否则自动从知识库目录同步"""
        if self._index_ready:
            return
        if self.vector_store.count() > 0:
            # 持久化数据已存在，重启后无需重新向量化
            self._index_ready = True
        else:
            self.reload_knowledge_base()

    def search(self, question: str, top_k: int = 3) -> List[Dict]:
        """从 Chroma 检索相关知识片段，返回 text/source/similarity/type"""
        self.ensure_ready()
        results = self.vector_store.search(question, top_k=top_k)
        normalized: List[Dict] = []
        for item in results:
            metadata = item.get("metadata") or {}
            distance = float(item.get("distance", 0.0))
            # Chroma 默认使用 cosine 距离：similarity = 1 - distance
            similarity = max(0.0, min(1.0, 1.0 - distance))
            normalized.append(
                {
                    "type": "kb",
                    "text": item.get("text", ""),
                    "source": metadata.get("source", "未知来源"),
                    "similarity": similarity,
                    "distance": distance,
                    "chunk_id": metadata.get("chunk_id"),
                }
            )
        return normalized

    def _should_fallback_to_web(self, local_results: List[Dict]) -> bool:
        if not self.web_search.enabled:
            return False
        if not local_results:
            return True
        best = max((r.get("similarity", 0.0) for r in local_results), default=0.0)
        return best < self.web_fallback_threshold

    def _build_context(self, local_results: List[Dict], web_results: List[Dict]) -> str:
        parts: List[str] = []
        if local_results:
            kb_lines = []
            for i, item in enumerate(local_results, 1):
                kb_lines.append(
                    f"[KB{i}] 来源：《{item.get('source', '未知来源')}》\n{item.get('text', '')}"
                )
            parts.append("【知识库资料】\n" + "\n\n".join(kb_lines))
        if web_results:
            web_lines = []
            for i, item in enumerate(web_results, 1):
                title = item.get("title") or item.get("source") or "网页来源"
                url = item.get("url") or ""
                snippet = item.get("text") or item.get("snippet") or ""
                web_lines.append(f"[WEB{i}] 标题：{title}\n链接：{url}\n摘要：{snippet}")
            parts.append("【联网搜索资料】\n" + "\n\n".join(web_lines))
        if not parts:
            return "（未检索到可用的知识库资料，也未获取到联网资料）"
        return "\n\n".join(parts)

    def _gather_context(self, question: str, top_k: int = 3) -> Dict:
        local_results = self.search(question, top_k=top_k)
        web_results: List[Dict] = []
        used_web = False
        if self._should_fallback_to_web(local_results):
            web_results = self.web_search.search(question, top_k=self.web_search_top_k)
            used_web = len(web_results) > 0
        context = self._build_context(local_results, web_results)
        sources = local_results + web_results
        return {
            "context": context,
            "sources": sources,
            "local_results": local_results,
            "web_results": web_results,
            "used_web": used_web,
        }

    def ask(self, question: str, top_k: int = 3) -> Dict:
        """RAG 问答：返回 answer + sources + context"""
        gathered = self._gather_context(question, top_k=top_k)
        answer = self.chain.invoke({"context": gathered["context"], "question": question})
        return {
            "answer": answer,
            "sources": gathered["sources"],
            "context": gathered["context"],
            "used_web": gathered["used_web"],
        }

    def chat_stream(self, question: str, top_k: int = 3) -> Iterator[str]:
        """流式 RAG 问答：先 yield 来源元信息，再 yield answer token"""
        gathered = self._gather_context(question, top_k=top_k)
        # 先把来源信息发给前端（main.py 会包装成 SSE JSON）
        yield {"__meta__": {"sources": gathered["sources"], "used_web": gathered["used_web"]}}

        for chunk in self.chain.stream({"context": gathered["context"], "question": question}):
            yield chunk

    def status(self) -> Dict:
        """返回 Chroma 知识库状态，便于前端/接口展示"""
        self.ensure_ready()
        total = self.vector_store.count()
        metadatas = self.vector_store.get_metadatas()
        source_counts = dict(Counter(m.get("source", "未知来源") for m in metadatas))
        return {
            "kb_dir": self.kb_dir,
            "document_count": total,
            "source_count": len(source_counts),
            "sources": source_counts,
            "embedding_model": self.embedding_model_name,
            "index_ready": total > 0,
            "vector_store": {
                "backend": "chroma",
                "dir": self.vector_store.persist_dir,
                "collection": self.vector_store.collection_name,
                "count": total,
            },
            "web_search": self.web_search.status(),
            "web_fallback_threshold": self.web_fallback_threshold,
        }
