"""
ingestion/pipeline.py
─────────────────────
Full ingestion pipeline:
  1. Load documents from disk
  2. Split into chunks
  3. Embed with sentence-transformers + store in Chroma
  4. Build Neo4j knowledge graph (optional, skipped if Neo4j not running)

Run:
    python -m ingestion.pipeline --source ./sample_docs
"""

import argparse
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_chroma import Chroma

from config.settings import get_settings
from ingestion.document_loader import load_directory, load_file, load_urls
from utils.logger import logger
from utils.llm_factory import get_embeddings, get_llm


def _ensure_metadata(docs: list[Document]) -> list[Document]:
    """
    Guarantees every chunk has non-empty metadata.
    Required for langchain-chroma compatibility — it splits docs into
    has-metadata / no-metadata groups internally; empty metadata causes
    an IndexError when it re-indexes into the embeddings list.
    """
    for i, doc in enumerate(docs):
        if not doc.metadata:
            doc.metadata = {}
        doc.metadata.setdefault("source", f"chunk_{i}")
        doc.metadata.setdefault("chunk_id", str(i))
        doc.metadata.setdefault("file_type", "unknown")
    return docs


def build_vector_store(docs: list[Document]) -> Chroma:
    """
    Embeds chunks with sentence-transformers and stores in local Chroma.
    sentence-transformers runs fully locally — no API key, no rate limits.
    """
    settings = get_settings()
    embeddings = get_embeddings()
    Path(settings.chroma_persist_dir).mkdir(parents=True, exist_ok=True)

    docs = _ensure_metadata(docs)

    logger.info(f"Upserting {len(docs)} chunks → Chroma at {settings.chroma_persist_dir}")
    vs = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        persist_directory=settings.chroma_persist_dir,
        collection_name="graphrag_docs",
    )
    logger.success(f"Chroma index built: {vs._collection.count()} vectors")
    return vs


def build_knowledge_graph(docs: list[Document]) -> None:
    """
    Extracts (entity, relation, entity) triples via Gemini + LLMGraphTransformer.
    Stores in Neo4j. Embedding dim=384 (all-MiniLM-L6-v2).
    Skipped gracefully if Neo4j is not running.
    """
    settings = get_settings()
    logger.info("Building Neo4j Knowledge Graph...")
    try:
        from langchain_experimental.graph_transformers import LLMGraphTransformer
        from langchain_neo4j import Neo4jGraph

        graph = Neo4jGraph(
            url=settings.neo4j_uri,
            username=settings.neo4j_username,
            password=settings.neo4j_password,
        )
        llm = get_llm(model_size="mini")
        transformer = LLMGraphTransformer(llm=llm)

        logger.info(f"Extracting graph triples from {len(docs)} docs...")
        graph_docs = transformer.convert_to_graph_documents(docs)
        graph.add_graph_documents(graph_docs, baseEntityLabel=True, include_source=True)
        logger.success(f"Knowledge graph built: {len(graph_docs)} graph documents")

        # all-MiniLM-L6-v2 = 384 dimensions
        graph.query("""
            CREATE VECTOR INDEX graphrag_node_embeddings IF NOT EXISTS
            FOR (n:__Entity__) ON n.embedding
            OPTIONS {indexConfig: {`vector.dimensions`: 384, `vector.similarityFunction`: 'cosine'}}
        """)
        logger.success("Neo4j vector index created (dim=384)")

    except Exception as e:
        logger.warning(f"Neo4j not available ({e}) — running in vector-only mode")


def split_documents(docs: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(docs)
    logger.info(f"Split {len(docs)} docs → {len(chunks)} chunks")
    return chunks


def run_ingestion(
    source_dir: str | None = None,
    file_path: str | None = None,
    urls: list[str] | None = None,
    build_graph: bool = True,
) -> None:
    raw_docs: list[Document] = []

    if source_dir:
        raw_docs += load_directory(source_dir)
    if file_path:
        raw_docs += load_file(file_path)
    if urls:
        raw_docs += load_urls(urls)

    if not raw_docs:
        logger.error("No documents loaded — aborting")
        return

    chunks = split_documents(raw_docs)
    build_vector_store(chunks)

    if build_graph:
        build_knowledge_graph(raw_docs[:50])

    logger.success("✅ Ingestion complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the ingestion pipeline")
    parser.add_argument("--source", type=str)
    parser.add_argument("--file", type=str)
    parser.add_argument("--urls", nargs="*")
    parser.add_argument("--no-graph", action="store_true")
    args = parser.parse_args()

    run_ingestion(
        source_dir=args.source,
        file_path=args.file,
        urls=args.urls,
        build_graph=not args.no_graph,
    )
