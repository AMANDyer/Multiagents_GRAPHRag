"""
graph/supervisor.py
────────────────────
Supervisor Orchestrator — the central brain of the LangGraph workflow.

The Supervisor is a ROUTING node (not an execution node).
It reads the current state and decides which node to call next.
It uses structured LLM output so its decisions are type-safe and auditable.

Routing logic:
  START → query_planner → retriever → context_optimizer → critic
        ↓ (critic scores)
  If overall < threshold AND iteration < max:
      → query_planner (rewrite + retrieve again)
  If needs_web_fallback AND tavily available:
      → web_fallback → context_optimizer → critic (again)
  If scores good OR max iterations reached:
      → synthesizer → END
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from graph.state import AgentState
from config.settings import get_settings
from utils.llm_factory import get_llm
from utils.logger import logger


# ── Routing decision schema ────────────────────────────────────────────────────

class SupervisorDecision(BaseModel):
    next_action: str = Field(
        description="One of: query_planner | retriever | context_optimizer | critic | web_fallback | synthesizer | end"
    )
    reasoning: str = Field(description="Brief explanation for the routing decision")


# ── Supervisor prompt ──────────────────────────────────────────────────────────

SUPERVISOR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an orchestration supervisor for a multi-agent RAG pipeline.
Based on the current state, decide which agent to invoke next.

Agents available:
- query_planner: Rewrite/expand the query (use when critique found gaps)
- retriever: Run hybrid vector+graph retrieval
- context_optimizer: Deduplicate and compress retrieved docs
- critic: Evaluate context quality
- web_fallback: Search the web (use when needs_web_fallback=true)
- synthesizer: Generate the final answer (use when quality is sufficient)
- end: Stop the pipeline

Rules:
1. Normal flow: query_planner → retriever → context_optimizer → critic
2. After critic: if overall_score < {threshold} AND iteration < {max_iter} → query_planner
3. After critic: if needs_web_fallback=true AND web available → web_fallback
4. After critic: if overall_score >= {threshold} OR iteration >= {max_iter} → synthesizer
5. Never loop more than {max_iter} times total.

Respond ONLY with JSON:
{{"next_action": "agent_name", "reasoning": "why"}}"""),
    ("human", """Current state:
- iteration: {iteration}
- overall_critique_score: {overall_score}
- needs_web_fallback: {needs_web}
- has_context: {has_context}
- web_available: {web_available}

What is the next action?"""),
])


# ── Deterministic router (used in conditional edges) ─────────────────────────

def supervisor_router(state: AgentState) -> str:
    """
    DETERMINISTIC routing function used as a LangGraph conditional edge.
    Does NOT call the LLM — uses pure logic for speed and reliability.

    Returns the name of the next node to execute.
    """
    settings = get_settings()
    iteration = state.get("iteration", 0)
    critique = state.get("critique", {})
    overall = critique.get("overall", 0.0) if critique else 0.0
    needs_web = state.get("needs_web_fallback", False)
    has_context = bool(state.get("optimized_context"))

    logger.info(
        f"[Supervisor] Routing | iter={iteration} | overall={overall:.2f} | "
        f"needs_web={needs_web} | has_context={has_context}"
    )

    # Max iterations reached → force synthesize
    if iteration >= settings.max_iterations:
        logger.info("[Supervisor] Max iterations reached → synthesizer")
        return "synthesizer"

    # Quality threshold met → synthesize
    if overall >= settings.confidence_threshold:
        logger.info(f"[Supervisor] Quality sufficient ({overall:.2f} >= {settings.confidence_threshold}) → synthesizer")
        return "synthesizer"

    # Web fallback needed and available
    if needs_web and settings.use_web_fallback:
        logger.info("[Supervisor] Web fallback triggered")
        return "web_fallback"

    # Still improving → loop back to query planner
    logger.info(f"[Supervisor] Quality insufficient ({overall:.2f}) → query_planner (iter {iteration+1})")
    return "query_planner"


# ── LLM-based supervisor node (optional, for explainability) ─────────────────

def supervisor_node(state: AgentState) -> AgentState:
    """
    Optional LangGraph node that uses the LLM to explain its routing decision.
    The actual routing uses supervisor_router (deterministic).
    This node just logs the LLM's reasoning for observability.
    """
    settings = get_settings()
    iteration = state.get("iteration", 0)
    critique = state.get("critique", {})
    overall = critique.get("overall", 0.0) if critique else 0.0

    # Get deterministic decision
    next_action = supervisor_router(state)

    logger.info(f"[Supervisor] Decision: {next_action}")

    return {
        **state,
        "next_action": next_action,
        "iteration": iteration + 1,  # Increment iteration counter
    }
