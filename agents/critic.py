"""
agents/critic.py
─────────────────
Critic / Verifier agent.

Evaluates the quality of retrieved context (or a draft answer) along
four dimensions and produces structured scores that drive the adaptive loop:
  - faithfulness:   Are claims supported by the retrieved passages?
  - relevance:      Do the passages actually address the question?
  - completeness:   Are all aspects of the question covered?
  - overall:        Weighted composite score

If overall < confidence_threshold, the Supervisor will rewrite the query
and retrieve again (up to max_iterations).
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from graph.state import AgentState, CritiqueResult
from utils.llm_factory import get_llm
from utils.logger import logger
from config.settings import get_settings


# ── Output schema ──────────────────────────────────────────────────────────────

class CritiqueOutput(BaseModel):
    faithfulness: float = Field(ge=0.0, le=1.0, description="Are claims grounded in retrieved docs?")
    relevance: float = Field(ge=0.0, le=1.0, description="Do docs answer the query?")
    completeness: float = Field(ge=0.0, le=1.0, description="Is the answer thorough?")
    overall: float = Field(ge=0.0, le=1.0, description="Weighted composite score")
    issues: list[str] = Field(description="Specific problems identified")
    suggestions: list[str] = Field(description="Specific improvements for next iteration")
    needs_web_fallback: bool = Field(description="True if internal knowledge is insufficient")


# ── Prompt ────────────────────────────────────────────────────────────────────

CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a rigorous quality evaluation agent for a RAG system.
Evaluate the retrieved context against the user's question on these dimensions:

1. faithfulness (0-1): Are any statements in the context unsupported or contradictory?
2. relevance (0-1): How well does the context address the specific question?
3. completeness (0-1): Are all parts of the question covered?
4. overall (0-1): Weighted score: 0.35*faithfulness + 0.40*relevance + 0.25*completeness

Also:
- List specific ISSUES found (e.g., "Missing information about X", "Contradictory claims about Y")
- List specific SUGGESTIONS for the next retrieval (e.g., "Search for more recent data on X")
- Set needs_web_fallback=true ONLY if the knowledge base clearly lacks the required information

Respond ONLY with valid JSON matching this exact schema:
{{
  "faithfulness": 0.0-1.0,
  "relevance": 0.0-1.0,
  "completeness": 0.0-1.0,
  "overall": 0.0-1.0,
  "issues": ["..."],
  "suggestions": ["..."],
  "needs_web_fallback": true/false
}}"""),
    ("human", """Question: {query}

Retrieved Context:
{context}

Evaluate the quality of this context for answering the question."""),
])


# ── Node function ──────────────────────────────────────────────────────────────

def critic_node(state: AgentState) -> AgentState:
    """
    LangGraph node: scores the retrieved context quality.

    Reads:  state["query"], state["optimized_context"]
    Writes: state["critique"], state["critique_history"], state["needs_web_fallback"]
    """
    query = state.get("query", "")
    context = state.get("optimized_context", "")
    iteration = state.get("iteration", 0)

    logger.info(f"[Critic] Evaluating context quality | iter={iteration}")

    if not context or context == "No context available.":
        # No context → lowest possible scores
        critique: CritiqueResult = {
            "faithfulness": 0.0,
            "relevance": 0.0,
            "completeness": 0.0,
            "overall": 0.0,
            "issues": ["No context was retrieved"],
            "suggestions": ["Try different search terms", "Enable web fallback"],
        }
        return {
            **state,
            "critique": critique,
            "critique_history": state.get("critique_history", []) + [critique],
            "needs_web_fallback": True,
        }

    llm = get_llm(model_size="mini")
    chain = CRITIC_PROMPT | llm | JsonOutputParser()

    try:
        result: dict = chain.invoke({
            "query": query,
            "context": context[:4000],  # Prevent token overflow
        })
        output = CritiqueOutput(**result)
    except Exception as e:
        logger.error(f"[Critic] LLM call failed: {e}")
        # Optimistic fallback — don't block the pipeline
        output = CritiqueOutput(
            faithfulness=0.7, relevance=0.7, completeness=0.7, overall=0.7,
            issues=[], suggestions=[], needs_web_fallback=False,
        )

    critique: CritiqueResult = {
        "faithfulness": output.faithfulness,
        "relevance": output.relevance,
        "completeness": output.completeness,
        "overall": output.overall,
        "issues": output.issues,
        "suggestions": output.suggestions,
    }

    logger.info(
        f"[Critic] Scores → faithfulness={output.faithfulness:.2f} | "
        f"relevance={output.relevance:.2f} | completeness={output.completeness:.2f} | "
        f"overall={output.overall:.2f}"
    )

    return {
        **state,
        "critique": critique,
        "critique_history": state.get("critique_history", []) + [critique],
        "needs_web_fallback": output.needs_web_fallback,
    }
