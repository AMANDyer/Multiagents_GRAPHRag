"""
graph/workflow.py
──────────────────
Main LangGraph StateGraph definition.

Wires all agent nodes together with conditional edges and
attaches the checkpointer for persistent sessions.

Graph topology:
  START
    │
    ▼
  query_planner ◄──────────────────────────────────────────────┐
    │                                                           │
    ▼                                                           │ (quality low)
  retriever                                                     │
    │                                                           │
    ▼                                                           │
  context_optimizer                                             │
    │                                                           │
    ▼                                                           │
  critic                                                        │
    │                                                           │
    ▼                                                           │
  supervisor_router ──(web fallback)──► web_fallback ──► context_optimizer
    │
    └──(quality ok / max iter)──► synthesizer ──► END
"""

from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver

from graph.state import AgentState
from graph.supervisor import supervisor_router, supervisor_node
from agents.query_planner import query_planner_node
from agents.retriever_node import retriever_node
from agents.context_optimizer import context_optimizer_node
from agents.critic import critic_node
from agents.synthesizer import synthesizer_node
from agents.web_fallback import web_fallback_node
from config.settings import get_settings
from utils.logger import logger


def build_graph(use_persistence: bool = True):
    """
    Constructs and compiles the LangGraph StateGraph.

    Args:
        use_persistence: If True, attaches a checkpointer for session memory.
                         Uses Postgres if configured, otherwise in-memory.

    Returns:
        Compiled LangGraph app ready for .invoke() / .stream()
    """
    settings = get_settings()

    # ── Build the graph ────────────────────────────────────────────────────────
    builder = StateGraph(AgentState)

    # ── Register nodes ─────────────────────────────────────────────────────────
    builder.add_node("query_planner", query_planner_node)
    builder.add_node("retriever", retriever_node)
    builder.add_node("context_optimizer", context_optimizer_node)
    builder.add_node("critic", critic_node)
    builder.add_node("supervisor", supervisor_node)
    builder.add_node("synthesizer", synthesizer_node)
    builder.add_node("web_fallback", web_fallback_node)

    # ── Entry point ────────────────────────────────────────────────────────────
    builder.add_edge(START, "query_planner")

    # ── Linear pipeline edges ──────────────────────────────────────────────────
    builder.add_edge("query_planner", "retriever")
    builder.add_edge("retriever", "context_optimizer")
    builder.add_edge("context_optimizer", "critic")
    builder.add_edge("critic", "supervisor")

    # ── Conditional routing after supervisor ──────────────────────────────────
    builder.add_conditional_edges(
        "supervisor",
        supervisor_router,
        {
            "query_planner": "query_planner",   # Loop: rewrite + retrieve again
            "web_fallback": "web_fallback",     # Escalate to web search
            "synthesizer": "synthesizer",        # Generate final answer
        },
    )

    # ── Web fallback re-enters optimization ───────────────────────────────────
    builder.add_edge("web_fallback", "context_optimizer")

    # ── Final output ──────────────────────────────────────────────────────────
    builder.add_edge("synthesizer", END)

    # ── Checkpointer (persistence) ────────────────────────────────────────────
    checkpointer = None
    if use_persistence:
        if settings.use_postgres_checkpointer:
            try:
                from langgraph.checkpoint.postgres import PostgresSaver
                checkpointer = PostgresSaver.from_conn_string(settings.postgres_uri)
                checkpointer.setup()
                logger.info("Using PostgreSQL checkpointer for persistence")
            except Exception as e:
                logger.warning(f"Postgres checkpointer failed: {e} — falling back to in-memory")
                checkpointer = MemorySaver()
        else:
            checkpointer = MemorySaver()
            logger.info("Using in-memory checkpointer (MemorySaver)")

    app = builder.compile(checkpointer=checkpointer)
    logger.success("LangGraph workflow compiled successfully")
    return app


# ── Singleton compiled app ─────────────────────────────────────────────────────

_app = None

def get_app():
    """Returns the singleton compiled graph app."""
    global _app
    if _app is None:
        _app = build_graph()
    return _app


# ── Convenience: run a single query ───────────────────────────────────────────

def run_query(query: str, session_id: str = "default") -> dict:
    """
    High-level helper to run a query through the full pipeline.

    Args:
        query:      The user's question.
        session_id: Thread ID for session persistence (same ID = same conversation).

    Returns:
        Dict with keys: final_answer, confidence, sources, critique_history, iteration
    """
    app = get_app()

    initial_state: AgentState = {
        "messages": [],
        "query": query,
        "original_query": query,
        "rewritten_queries": [],
        "vector_docs": [],
        "graph_docs": [],
        "web_docs": [],
        "retrieved_docs": [],
        "optimized_context": "",
        "graph_context": "",
        "critique": {},
        "critique_history": [],
        "iteration": 0,
        "next_action": "",
        "needs_web_fallback": False,
        "final_answer": "",
        "confidence": 0.0,
        "sources": [],
        "human_feedback": None,
        "awaiting_human": False,
        "session_id": session_id,
        "error": None,
    }

    config = {"configurable": {"thread_id": session_id}}

    logger.info(f"Running query: '{query[:80]}' | session={session_id}")

    try:
        final_state = app.invoke(initial_state, config=config)
        return {
            "final_answer": final_state.get("final_answer", "No answer generated"),
            "confidence": final_state.get("confidence", 0.0),
            "sources": final_state.get("sources", []),
            "critique_history": final_state.get("critique_history", []),
            "iteration": final_state.get("iteration", 0),
            "rewritten_queries": final_state.get("rewritten_queries", []),
            "graph_context": final_state.get("graph_context", ""),
        }
    except Exception as e:
        logger.error(f"Workflow error: {e}")
        return {
            "final_answer": f"An error occurred: {str(e)}",
            "confidence": 0.0,
            "sources": [],
            "critique_history": [],
            "iteration": 0,
            "rewritten_queries": [],
            "graph_context": "",
        }
