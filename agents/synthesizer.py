"""
agents/synthesizer.py
──────────────────────
Synthesizer / Reporter agent.

Takes the optimized context and generates the final answer with:
  - Inline source citations [Source N]
  - Structured reasoning
  - Confidence score
  - Full source metadata list

This is the final node before returning to the user.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field

from graph.state import AgentState, SourceCitation
from utils.llm_factory import get_llm
from utils.logger import logger


# ── Output schema ──────────────────────────────────────────────────────────────

class SynthesisOutput(BaseModel):
    answer: str = Field(description="The complete answer with inline [Source N] citations")
    confidence: float = Field(ge=0.0, le=1.0, description="Overall confidence in the answer")
    reasoning: str = Field(description="Brief explanation of how the answer was derived")
    source_ids_used: list[str] = Field(description="List of source IDs actually cited in the answer")


# ── Prompt ────────────────────────────────────────────────────────────────────

SYNTHESIZER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a precise, expert research analyst. Your job is to synthesize retrieved context into a comprehensive, well-cited answer.

Instructions:
- Answer the question fully using ONLY information from the provided context.
- Cite sources inline using [Source N] notation whenever you use information from that source.
- If the context is insufficient, say so clearly and explain what is missing.
- Structure your answer with clear paragraphs. Use markdown for readability.
- Be factually precise — do not add information not in the context.
- Assign a confidence score: 0.9+ = very confident, 0.7-0.9 = moderately confident, <0.7 = limited confidence.

Respond ONLY with valid JSON:
{{
  "answer": "Full answer with [Source N] citations...",
  "confidence": 0.0-1.0,
  "reasoning": "Brief explanation of how you derived the answer",
  "source_ids_used": ["source_id_1", "source_id_2"]
}}"""),
    ("human", """Question: {query}

{context}

Synthesize a comprehensive, cited answer."""),
])


# ── Source list builder ────────────────────────────────────────────────────────

def _build_source_citations(retrieved_docs: list[dict]) -> list[SourceCitation]:
    """Convert raw retrieved_docs into structured SourceCitation objects."""
    citations: list[SourceCitation] = []
    for i, doc in enumerate(retrieved_docs[:10]):
        meta = doc.get("metadata", {})
        citation: SourceCitation = {
            "source_id": doc.get("source_id", f"source_{i+1}"),
            "title": meta.get("title") or meta.get("file_name") or doc.get("source_id", f"Source {i+1}"),
            "source_type": doc.get("source_type", "unknown"),
            "excerpt": doc["content"][:300] + "..." if len(doc["content"]) > 300 else doc["content"],
            "relevance_score": doc.get("score", 0.0),
            "url": doc.get("url") or meta.get("source"),
        }
        citations.append(citation)
    return citations


# ── Node function ──────────────────────────────────────────────────────────────

def synthesizer_node(state: AgentState) -> AgentState:
    """
    LangGraph node: generates the final cited answer.

    Reads:  state["query"], state["optimized_context"], state["retrieved_docs"]
    Writes: state["final_answer"], state["confidence"], state["sources"]
    """
    query = state.get("query", "")
    context = state.get("optimized_context", "")
    retrieved_docs = state.get("retrieved_docs", [])
    iteration = state.get("iteration", 0)

    logger.info(f"[Synthesizer] Generating final answer | iter={iteration}")

    if not context:
        return {
            **state,
            "final_answer": "I could not find sufficient information to answer this question.",
            "confidence": 0.0,
            "sources": [],
        }

    llm = get_llm(model_size="full", temperature=0.1)  # Full model for best synthesis
    chain = SYNTHESIZER_PROMPT | llm | JsonOutputParser()

    try:
        result: dict = chain.invoke({
            "query": query,
            "context": context[:6000],
        })
        output = SynthesisOutput(**result)
    except Exception as e:
        logger.error(f"[Synthesizer] LLM call failed: {e}")
        # Fallback: return context directly
        return {
            **state,
            "final_answer": f"Based on retrieved context:\n\n{context[:2000]}",
            "confidence": 0.5,
            "sources": _build_source_citations(retrieved_docs),
        }

    sources = _build_source_citations(retrieved_docs)

    logger.info(f"[Synthesizer] Done | confidence={output.confidence:.2f} | len={len(output.answer)}")

    return {
        **state,
        "final_answer": output.answer,
        "confidence": output.confidence,
        "sources": sources,
    }
