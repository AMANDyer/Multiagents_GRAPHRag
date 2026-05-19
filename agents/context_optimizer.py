"""
agents/context_optimizer.py
─────────────────────────────
Context Optimizer agent.

Takes the raw retrieved documents and:
  1. Removes near-duplicate passages (deduplication)
  2. Compresses long passages to their most relevant sentences
  3. Prepends the graph context (entity/relationship paths)
  4. Formats everything into a clean context string for the Synthesizer

This dramatically reduces token usage and improves answer quality.
"""

import re
from langchain_core.prompts import ChatPromptTemplate
from graph.state import AgentState
from utils.llm_factory import get_llm
from utils.logger import logger


# ── Prompt for LLM-based compression ──────────────────────────────────────────

COMPRESS_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a context compression expert. Given a user question and a document passage,
extract ONLY the sentences that are directly relevant to answering the question.
Keep all facts, numbers, names, and specific claims. Remove filler and off-topic content.
Return only the compressed passage — no preamble, no commentary."""),
    ("human", "Question: {query}\n\nPassage:\n{passage}\n\nCompressed relevant extract:"),
])


def _deduplicate(docs: list[dict], similarity_threshold: float = 0.85) -> list[dict]:
    """
    Simple shingle-based deduplication.
    Removes passages that share > threshold overlap with a previously seen passage.
    """
    unique: list[dict] = []
    seen_shingles: list[set] = []

    def shingle(text: str, n: int = 5) -> set:
        words = text.lower().split()
        return set(" ".join(words[i:i+n]) for i in range(len(words)-n+1))

    for doc in docs:
        doc_shingles = shingle(doc["content"])
        is_dup = False
        for seen in seen_shingles:
            if not seen or not doc_shingles:
                continue
            overlap = len(doc_shingles & seen) / len(doc_shingles | seen)
            if overlap > similarity_threshold:
                is_dup = True
                break
        if not is_dup:
            unique.append(doc)
            seen_shingles.append(doc_shingles)

    logger.debug(f"[ContextOptimizer] Dedup: {len(docs)} → {len(unique)} docs")
    return unique


def _compress_passage(query: str, passage: str, llm) -> str:
    """
    Uses the LLM to compress a long passage to its most relevant sentences.
    Only compresses if passage exceeds 400 chars (short passages kept as-is).
    """
    if len(passage) < 400:
        return passage
    try:
        result = COMPRESS_PROMPT | llm
        response = result.invoke({"query": query, "passage": passage[:2000]})
        compressed = response.content.strip()
        return compressed if compressed else passage
    except Exception as e:
        logger.warning(f"[ContextOptimizer] Compression failed: {e}")
        return passage[:600]  # Hard truncation fallback


def context_optimizer_node(state: AgentState) -> AgentState:
    """
    LangGraph node: deduplicates and compresses retrieved documents.

    Reads:  state["retrieved_docs"], state["graph_context"], state["query"]
    Writes: state["optimized_context"]
    """
    query = state.get("query", "")
    docs = state.get("retrieved_docs", [])
    graph_context = state.get("graph_context", "")

    logger.info(f"[ContextOptimizer] Processing {len(docs)} docs for query: '{query[:60]}'")

    if not docs:
        logger.warning("[ContextOptimizer] No documents to optimize")
        return {**state, "optimized_context": graph_context or "No context available."}

    # Step 1: Deduplicate
    unique_docs = _deduplicate(docs)

    # Step 2: Compress each passage (use mini model for cost efficiency)
    llm = get_llm(model_size="mini")
    compressed_passages: list[str] = []
    for i, doc in enumerate(unique_docs[:8]):  # Cap at 8 docs
        source = doc.get("source_id", f"doc_{i}")
        score = doc.get("score", 0.0)
        compressed = _compress_passage(query, doc["content"], llm)
        compressed_passages.append(
            f"[Source {i+1} | {doc.get('source_type','?').upper()} | score={score:.2f} | {source}]\n{compressed}"
        )

    # Step 3: Build final context string
    sections: list[str] = []

    if graph_context:
        sections.append(f"=== KNOWLEDGE GRAPH CONTEXT ===\n{graph_context}")

    sections.append("=== RETRIEVED DOCUMENT PASSAGES ===\n" + "\n\n".join(compressed_passages))

    optimized = "\n\n".join(sections)

    logger.info(f"[ContextOptimizer] Optimized context: {len(optimized)} chars (from {sum(len(d['content']) for d in docs)} raw)")

    return {**state, "optimized_context": optimized}
