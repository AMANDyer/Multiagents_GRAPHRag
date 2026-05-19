"""
retrieval/hybrid_retriever.py
──────────────────────────────
Hybrid retrieval: Chroma (vector) + Neo4j (graph).
Embeddings: sentence-transformers all-MiniLM-L6-v2 (local, free, dim=384).
Reranking : score-based sort (no paid API).
"""

from langchain_chroma import Chroma
from config.settings import get_settings
from utils.logger import logger
from utils.llm_factory import get_embeddings


def _load_vector_store() -> Chroma:
    settings = get_settings()
    return Chroma(
        persist_directory=settings.chroma_persist_dir,
        embedding_function=get_embeddings(),
        collection_name="graphrag_docs",
    )


def vector_search(query: str, k: int | None = None) -> list[dict]:
    """Semantic similarity search against Chroma."""
    settings = get_settings()
    k = k or settings.top_k_vector
    try:
        vs = _load_vector_store()
        results = vs.similarity_search_with_relevance_scores(query, k=k)
        docs = []
        for doc, score in results:
            docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
                "source_type": "vector",
                "source_id": doc.metadata.get("source", "unknown"),
            })
        logger.debug(f"Vector search: {len(docs)} results")
        return docs
    except Exception as e:
        logger.error(f"Vector search failed: {e}")
        return []


def graph_search(query: str, k: int | None = None) -> tuple[list[dict], str]:
    """
    Neo4j GraphRAG search. Returns (docs, graph_context_string).
    Skipped gracefully if Neo4j is not running — falls back to vector-only.
    Note: Neo4j vector index uses dim=384 (all-MiniLM-L6-v2).
    """
    settings = get_settings()
    k = k or settings.top_k_graph
    docs: list[dict] = []
    graph_context = ""

    try:
        from langchain_community.vectorstores import Neo4jVector
        from langchain_neo4j import Neo4jGraph

        neo4j_vs = Neo4jVector.from_existing_index(
            embedding=get_embeddings(),
            url=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
            index_name="graphrag_node_embeddings",
            node_label="__Entity__",
            text_node_property="id",
        )
        results = neo4j_vs.similarity_search_with_relevance_scores(query, k=k)
        for doc, score in results:
            docs.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": float(score),
                "source_type": "graph",
                "source_id": f"graph::{doc.metadata.get('id', 'node')}",
            })

        graph = Neo4jGraph(
            url=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
        )
        entity_names = [d["metadata"].get("id", "") for d in docs[:3] if d.get("metadata")]
        if entity_names:
            rows = graph.query(
                """MATCH (e:__Entity__)-[r]-(related:__Entity__)
                   WHERE e.id IN $names
                   RETURN e.id AS entity, type(r) AS relation, related.id AS related_entity
                   LIMIT 30""",
                {"names": entity_names},
            )
            if rows:
                lines = [f"- {r['entity']} --[{r['relation']}]--> {r['related_entity']}" for r in rows]
                graph_context = "Knowledge Graph Context:\n" + "\n".join(lines)

        logger.debug(f"Graph search: {len(docs)} nodes")
    except Exception as e:
        logger.warning(f"Graph search skipped (Neo4j unavailable): {e}")

    return docs, graph_context


def rerank_documents(docs: list[dict], top_k: int | None = None) -> list[dict]:
    """Sort by relevance score descending — no external API needed."""
    settings = get_settings()
    top_k = top_k or settings.top_k_rerank
    return sorted(docs, key=lambda d: d.get("score", 0), reverse=True)[:top_k]


def hybrid_retrieve(query: str) -> tuple[list[dict], list[dict], str]:
    """
    Runs vector + graph retrieval, merges, deduplicates, reranks.
    Returns: (vector_docs, graph_docs, graph_context)
    """
    logger.info(f"Hybrid retrieval: '{query[:80]}'")

    v_docs = vector_search(query)
    g_docs, graph_context = graph_search(query)

    seen: set[str] = set()
    merged: list[dict] = []
    for doc in v_docs + g_docs:
        key = doc["content"][:200]
        if key not in seen:
            seen.add(key)
            merged.append(doc)

    reranked = rerank_documents(merged)
    logger.info(f"Retrieval: {len(v_docs)} vector + {len(g_docs)} graph → {len(reranked)} merged")
    return v_docs, g_docs, graph_context
