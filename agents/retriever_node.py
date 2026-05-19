"""
agents/retriever_node.py
─────────────────────────
Hybrid Retriever agent node.

Calls hybrid_retrieve() and writes results into AgentState.
This node is a thin adapter between the retrieval logic
(retrieval/hybrid_retriever.py) and the LangGraph state.
"""

from graph.state import AgentState
from retrieval.hybrid_retriever import hybrid_retrieve
from utils.logger import logger


def retriever_node(state: AgentState) -> AgentState:
    """
    LangGraph node: runs hybrid (vector + graph) retrieval.

    Reads:  state["query"]
    Writes: state["vector_docs"], state["graph_docs"],
            state["graph_context"], state["retrieved_docs"]
    """
    query = state.get("query", "")
    iteration = state.get("iteration", 0)

    logger.info(f"[Retriever] Running hybrid retrieval | iter={iteration} | query='{query[:60]}'")

    v_docs, g_docs, graph_context = hybrid_retrieve(query)

    # Merge all docs into retrieved_docs (already reranked inside hybrid_retrieve)
    seen: set[str] = set()
    merged: list[dict] = []
    for doc in v_docs + g_docs:
        key = doc["content"][:200]
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    logger.info(
        f"[Retriever] Results → vector={len(v_docs)}, graph={len(g_docs)}, "
        f"merged+deduped={len(merged)}"
    )

    return {
        **state,
        "vector_docs": v_docs,
        "graph_docs": g_docs,
        "graph_context": graph_context,
        "retrieved_docs": merged,
    }
