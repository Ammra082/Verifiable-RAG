"""
Verifiable RAG — Web Search Service
Uses DuckDuckGo (free, no API key) with retry logic to retrieve live web results.
"""
import time
from dataclasses import dataclass
from loguru import logger


@dataclass
class WebResult:
    title: str
    url: str
    snippet: str

    def to_context_block(self, index: int) -> str:
        return "[Source {}] {}\nURL: {}\n{}".format(index, self.title, self.url, self.snippet)


def web_search(query: str, max_results: int = 5) -> list:
    """
    Search DuckDuckGo with retry logic.
    Returns list of WebResult objects. Empty list on failure (never raises).
    """
    for attempt in range(3):
        try:
            from duckduckgo_search import DDGS
            results = []
            with DDGS() as ddgs:
                for r in ddgs.text(
                    query,
                    max_results=max_results,
                    region="wt-wt",          # worldwide, avoids geo-blocks
                    safesearch="off",
                ):
                    title = r.get("title", "")
                    url = r.get("href", "") or r.get("url", "")
                    snippet = r.get("body", "") or r.get("snippet", "")
                    if url and snippet:
                        results.append(WebResult(title=title, url=url, snippet=snippet))

            if results:
                logger.info("Web search '{}' -> {} results (attempt {})".format(
                    query[:60], len(results), attempt + 1))
                return results

            # Empty results — wait and retry
            time.sleep(1.5)

        except Exception as e:
            logger.warning("Web search attempt {} failed: {}".format(attempt + 1, e))
            if attempt < 2:
                time.sleep(2)

    logger.error("Web search exhausted all retries for: {}".format(query[:60]))
    return []


def build_web_context(results: list) -> str:
    """Build an indexed context string from web results for LLM injection."""
    if not results:
        return ""
    return "\n\n---\n\n".join(r.to_context_block(i + 1) for i, r in enumerate(results))
