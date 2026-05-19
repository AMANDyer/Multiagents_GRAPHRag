"""
agents/web_fallback.py
───────────────────────
Web Fallback agent using Tavily Search API.

Triggered by the Supervisor when:
  - state["needs_web_fallback"] is True, AND
  - Tavily API key is configured

Fetches live web results and appends them to retrieved_docs.
"""

from graph.state import AgentState
from config.settings import get_settings
from utils.logger import logger


def web_fallback_node(state: AgentState) -> AgentState:
    """
    LangGraph node: searches the web via Tavily and appends results.

    Reads:  state["query"]
    Writes: state["web_docs"], state["retrieved_docs"] (appended)
    """
    settings = get_settings()
    query = state.get("query", "")

    if not settings.use_web_fallback:
        logger.warning("[WebFallback] Tavily API key not set — skipping web search")
        return state

    logger.info(f"[WebFallback] Searching web for: '{query[:80]}'")

    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=settings.tavily_api_key)

        response = client.search(
            query=query,
            search_depth="advanced",
            max_results=5,
            include_answer=True,
        )

        web_docs: list[dict] = []

        # Tavily direct answer
        if response.get("answer"):
            web_docs.append({
                "content": f"Web Summary: {response['answer']}",
                "metadata": {"source": "tavily_summary", "type": "web_answer"},
                "score": 0.9,
                "source_type": "web",
                "source_id": "tavily::summary",
            })

        # Individual search results
        for result in response.get("results", []):
            web_docs.append({
                "content": result.get("content", ""),
                "metadata": {
                    "source": result.get("url", ""),
                    "title": result.get("title", ""),
                    "published_date": result.get("published_date", ""),
                },
                "score": result.get("score", 0.5),
                "source_type": "web",
                "source_id": f"web::{result.get('url', 'unknown')}",
                "url": result.get("url"),
            })

        logger.info(f"[WebFallback] Found {len(web_docs)} web results")

        # Merge with existing retrieved docs
        existing = state.get("retrieved_docs", [])
        merged = existing + web_docs

        return {
            **state,
            "web_docs": web_docs,
            "retrieved_docs": merged,
        }

    except Exception as e:
        logger.error(f"[WebFallback] Tavily search failed: {e}")
        return state
