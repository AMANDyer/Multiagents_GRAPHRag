# 🧠 Agentic Adaptive GraphRAG Intelligence Platform

A production-grade multi-agent RAG system built with **LangGraph**, combining Vector RAG + GraphRAG (Neo4j), adaptive self-correcting retrieval loops, supervisor orchestration, and a professional dark-themed UI.

---

## 🏗️ Architecture

```mermaid
graph TD
    A([User Query]) --> B[Query Planner / Rewriter]
    B --> C[Hybrid Retriever]
    C --> C1[Vector Store<br/>Chroma/Pinecone/PGVector]
    C --> C2[Neo4j GraphRAG<br/>Entity + Relationship Search]
    C1 --> D[Context Optimizer]
    C2 --> D
    D --> E[Critic / Verifier<br/>faithfulness · relevance · completeness]
    E --> F{Supervisor Router}
    F -- quality low, iter < max --> B
    F -- needs web fallback --> G[Web Fallback<br/>Tavily Search]
    G --> D
    F -- quality ok OR max iter --> H[Synthesizer / Reporter<br/>cited answer + confidence]
    H --> I([Final Answer + Sources])

    style A fill:#00f5d4,color:#080d1a
    style I fill:#00f5d4,color:#080d1a
    style F fill:#8b5cf6,color:#fff
```

---

## 🚀 Quick Start

### 1. Clone & Install

```bash
git clone <repo>
cd agentic_graphrag

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env — at minimum set:
#   OPENAI_API_KEY=sk-...
#   NEO4J_URI / NEO4J_USERNAME / NEO4J_PASSWORD
```

### 3. Start Neo4j (Docker)

```bash
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/yourpassword \
  -e NEO4J_PLUGINS='["apoc","graph-data-science"]' \
  neo4j:5
```

### 4. Ingest Documents

```bash
# Place your PDFs/TXTs/MDs in sample_docs/
python -m ingestion.pipeline --source ./sample_docs

# Or ingest URLs:
python -m ingestion.pipeline --urls https://example.com/paper.html

# Skip graph building (vector-only mode):
python -m ingestion.pipeline --source ./sample_docs --no-graph
```

### 5. Run the UI

```bash
streamlit run frontend/app.py
# Open: http://localhost:8501
```

### 6. Run Evaluation

```bash
python evaluation/eval_notebook.py
```

---

## 📁 Project Structure

```
agentic_graphrag/
├── config/
│   ├── __init__.py
│   └── settings.py          # Pydantic BaseSettings — all env vars
│
├── ingestion/
│   ├── __init__.py
│   ├── document_loader.py   # PDF/TXT/DOCX/MD/URL loaders
│   └── pipeline.py          # Full ingest: split → vector → graph
│
├── retrieval/
│   ├── __init__.py
│   └── hybrid_retriever.py  # Vector + GraphRAG + Cohere reranking
│
├── agents/
│   ├── __init__.py
│   ├── query_planner.py     # Query rewriter with critique feedback
│   ├── retriever_node.py    # LangGraph node wrapping hybrid_retriever
│   ├── context_optimizer.py # Dedup + LLM compression
│   ├── critic.py            # LLM-as-Judge quality scorer
│   ├── synthesizer.py       # Final answer with inline citations
│   └── web_fallback.py      # Tavily web search fallback
│
├── graph/
│   ├── __init__.py
│   ├── state.py             # AgentState TypedDict + reducers
│   ├── supervisor.py        # Routing logic (deterministic + LLM)
│   └── workflow.py          # StateGraph assembly + run_query()
│
├── evaluation/
│   ├── __init__.py
│   └── eval_notebook.py     # RAGAS + ablation study
│
├── frontend/
│   ├── __init__.py
│   └── app.py               # Streamlit UI (dark glassmorphism)
│
├── utils/
│   ├── __init__.py
│   ├── logger.py            # Loguru structured logging
│   └── llm_factory.py       # Cached LLM + embedding factories
│
├── sample_docs/             # Place your test documents here
├── data/                    # Auto-created: chroma_db, etc.
├── logs/                    # Auto-created: app.log
├── .env.example
├── requirements.txt
└── README.md
```

---

## ⚙️ Key Features

| Feature | Implementation |
|---|---|
| Adaptive retrieval loops | Critic → Supervisor → Query Planner cycle |
| Hybrid retrieval | Vector (Chroma/Pinecone) + GraphRAG (Neo4j) in parallel |
| Reranking | Cohere Rerank v3 (falls back to score sort) |
| Knowledge graph | LLMGraphTransformer → Neo4j + vector index |
| Persistent sessions | MemorySaver (dev) / PostgreSQL (prod) |
| Source citations | Inline [Source N] with metadata |
| Web fallback | Tavily Search API |
| Observability | LangSmith full tracing |
| Evaluation | RAGAS metrics + LLM-as-Judge |
| Modular LLMs | Swap OpenAI ↔ Anthropic via .env |

---

## 🔧 Swap Components

**Change LLM:**
```env
OPENAI_MODEL=gpt-4o-mini      # cheaper
ANTHROPIC_API_KEY=sk-ant-...  # use Claude as fallback
```

**Change vector store:**
```env
VECTOR_STORE=pinecone
PINECONE_API_KEY=pc-...
```

**Enable Postgres persistence:**
```env
POSTGRES_URI=postgresql://user:pass@localhost:5432/graphrag
```

---

## 📊 Evaluation Output

Running `eval_notebook.py` produces a CSV at `evaluation/results/ablation_results.csv`:

| Strategy | Faithfulness | Answer Relevancy | Context Precision | Context Recall |
|---|---|---|---|---|
| Naive RAG | ~0.65 | ~0.70 | ~0.60 | ~0.55 |
| Full Agentic GraphRAG | ~0.87 | ~0.89 | ~0.84 | ~0.81 |

*(Actual numbers depend on your documents and questions.)*

---

## 🛠️ Troubleshooting

**Neo4j connection failed:** Check `NEO4J_URI` and that Docker is running.

**Chroma not found:** Run `python -m ingestion.pipeline --source ./sample_docs` first.

**OpenAI rate limit:** Switch to `gpt-4o-mini` in `.env`.

**LangSmith traces not appearing:** Verify `LANGCHAIN_API_KEY` and `LANGCHAIN_TRACING_V2=true`.
