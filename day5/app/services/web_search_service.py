from typing import List, Dict

from ddgs import DDGS


class WebSearchService:
    """联网搜索兜底服务（当知识库未命中时使用）"""

    def __init__(
        self,
        enabled: bool = True,
        provider: str = "ddgs",
        max_results: int = 5,
        region: str = "wt-wt",
    ):
        self.enabled = enabled
        self.provider = provider
        self.max_results = max_results
        self.region = region

    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """搜索网页，返回统一结构的来源列表。失败时返回空列表。"""
        if not self.enabled or not query or not query.strip():
            return []

        query = query.strip()
        limit = max(1, min(top_k, self.max_results))

        if self.provider == "ddgs":
            return self._search_ddgs(query, limit)

        # 未知 provider 时兜底到 ddgs
        return self._search_ddgs(query, limit)

    def _search_ddgs(self, query: str, top_k: int) -> List[Dict]:
        results: List[Dict] = []
        try:
            with DDGS() as ddgs:
                rows = ddgs.text(
                    query,
                    max_results=top_k,
                    region=self.region,
                    safesearch="moderate",
                )
                for row in rows or []:
                    title = (row.get("title") or "").strip()
                    url = (row.get("href") or row.get("url") or "").strip()
                    snippet = (row.get("body") or row.get("snippet") or "").strip()
                    if not (title or url or snippet):
                        continue
                    results.append(
                        {
                            "type": "web",
                            "source": title or url or "网页来源",
                            "title": title,
                            "url": url,
                            "text": snippet,
                            "snippet": snippet,
                        }
                    )
        except Exception as e:
            # 搜索失败不抛出，交给上层做降级提示
            print(f"⚠️ 联网搜索失败: {e}")
            return []
        return results

    def status(self) -> Dict:
        return {
            "enabled": self.enabled,
            "provider": self.provider,
            "max_results": self.max_results,
            "region": self.region,
        }
