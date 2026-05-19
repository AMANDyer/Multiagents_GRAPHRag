"""
agents/query_planner.py
────────────────────────
Query Planner / Rewriter agent.

Responsibilities:
  - Analyse the user query and produce multiple expanded/reformulated variants.
  - On subsequent iterations, incorporate critique feedback to write better queries.
  - Each variant targets a different retrieval angle (direct, broader, entity-focused).
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from graph.state import AgentState
from utils.llm_factory import get_llm
from utils.logger import logger


# ── Output schema ──────────────────────────────────────────────────────────────

class QueryPlan(BaseModel):
    """Structured output from the Query Planner."""
    primary_query: str = Field(description="The clearest, most direct reformulation of the user's question")
    variants: list[str] = Field(description="2-3 alternative query phrasings targeting different retrieval angles")
    key_entities: list[str] = Field(description="Important named entities, concepts, or terms in the query")
    query_type: str = Field(description="One of: factual | analytical | comparative | exploratory")


# ── Prompt ────────────────────────────────────────────────────────────────────

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are an expert query planning agent for a Retrieval-Augmented Generation system.
Your job is to analyze a user question and produce structured search queries that will maximize retrieval quality.

Guidelines:
- Rewrite the primary query to be clear, specific, and retrieval-friendly.
- Generate 2-3 variants covering: broader context, specific entities, and related concepts.
- Identify key named entities (people, organizations, concepts, events).
- Classify the query type.

If critique feedback is provided, use it to produce better-targeted queries that fix the identified gaps.

Respond ONLY with valid JSON matching this schema:
{{
  "primary_query": "...",
  "variants": ["...", "..."],
  "key_entities": ["...", "..."],
  "query_type": "factual|analytical|comparative|exploratory"
}}"""),
    ("human", """Original query: {query}

Iteration: {iteration}
Previous critique (if any): {critique}

Generate the query plan."""),
])


# ── Node function ──────────────────────────────────────────────────────────────

def query_planner_node(state: AgentState) -> AgentState:
    """
    LangGraph node: plans and rewrites the query.
    Updates state with the best query variant and appends all variants to history.
    """
    query = state.get("query", "")
    iteration = state.get("iteration", 0)
    critique = state.get("critique", {})

    logger.info(f"[QueryPlanner] iteration={iteration} query='{query[:60]}'")

    # Format critique feedback for the prompt
    critique_text = "None"
    if critique and iteration > 0:
        issues = critique.get("issues", [])
        suggestions = critique.get("suggestions", [])
        critique_text = f"Issues: {issues}\nSuggestions: {suggestions}"

    llm = get_llm(model_size="mini")
    chain = PLANNER_PROMPT | llm | JsonOutputParser()

    try:
        result: dict = chain.invoke({
            "query": query,
            "iteration": iteration,
            "critique": critique_text,
        })
        plan = QueryPlan(**result)
    except Exception as e:
        logger.error(f"[QueryPlanner] LLM call failed: {e}")
        # Graceful fallback — use original query unchanged
        return {
            **state,
            "rewritten_queries": state.get("rewritten_queries", []) + [query],
        }

    # Use the primary_query for retrieval
    all_variants = [plan.primary_query] + plan.variants
    existing = state.get("rewritten_queries", [])

    logger.debug(f"[QueryPlanner] primary='{plan.primary_query}' | variants={plan.variants}")

    return {
        **state,
        "query": plan.primary_query,
        "rewritten_queries": existing + [v for v in all_variants if v not in existing],
    }
