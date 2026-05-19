"""
evaluation/eval_notebook.py
────────────────────────────
RAGAS-based evaluation + ablation study.

Compares three RAG strategies on a sample Q&A dataset:
  1. Naive RAG         — simple vector retrieval, no agents
  2. GraphRAG only     — Neo4j entity retrieval, no vector
  3. Full Agentic RAG  — this system (adaptive loops, hybrid, reranking)

Run:
    python evaluation/eval_notebook.py
"""

import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)
import pandas as pd
from utils.logger import logger
from utils.llm_factory import get_llm, get_embeddings


# ── Sample evaluation dataset ─────────────────────────────────────────────────
# In production, replace with your real Q&A pairs and ground-truth answers.

EVAL_SAMPLES = [
    {
        "question": "What is the main methodology described in the research?",
        "ground_truth": "The paper describes a hybrid approach combining neural and symbolic methods.",
    },
    {
        "question": "Who are the key authors and institutions mentioned?",
        "ground_truth": "The research was conducted by multiple university collaborators.",
    },
    {
        "question": "What datasets were used for evaluation?",
        "ground_truth": "Standard benchmark datasets were used including publicly available corpora.",
    },
    {
        "question": "What are the main findings and contributions?",
        "ground_truth": "The system achieves state-of-the-art performance on knowledge retrieval tasks.",
    },
    {
        "question": "What limitations does the paper acknowledge?",
        "ground_truth": "Scalability and computational cost are identified as primary limitations.",
    },
]


# ── Strategy: Naive RAG ────────────────────────────────────────────────────────

def run_naive_rag(question: str) -> tuple[str, list[str]]:
    """Simple single-shot vector retrieval + direct LLM answer. No agents."""
    from retrieval.hybrid_retriever import vector_search
    from langchain_core.prompts import ChatPromptTemplate

    docs = vector_search(question, k=3)
    context = "\n\n".join(d["content"][:500] for d in docs)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the question using only the provided context."),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ])
    llm = get_llm(model_size="mini")
    response = (prompt | llm).invoke({"context": context, "question": question})

    return response.content, [d["content"][:300] for d in docs]


# ── Strategy: Full Agentic RAG ─────────────────────────────────────────────────

def run_agentic_rag(question: str) -> tuple[str, list[str]]:
    """Full pipeline with adaptive loops and hybrid retrieval."""
    from graph.workflow import run_query
    result = run_query(question, session_id=f"eval_{hash(question)}")
    contexts = [s.get("excerpt", "") for s in result.get("sources", [])]
    return result["final_answer"], contexts


# ── RAGAS evaluation helper ────────────────────────────────────────────────────

def evaluate_strategy(
    name: str,
    answers: list[str],
    contexts: list[list[str]],
    questions: list[str],
    ground_truths: list[str],
) -> dict:
    """Runs RAGAS evaluation metrics on a strategy's outputs."""
    logger.info(f"Evaluating strategy: {name}")

    dataset = Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })

    from ragas.llms import LangchainLLMWrapper
    from ragas.embeddings import LangchainEmbeddingsWrapper

    llm = get_llm(model_size="mini")
    embeddings = get_embeddings()

    result = evaluate(
        dataset=dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(embeddings),
    )

    scores = result.to_pandas().mean(numeric_only=True).to_dict()
    scores["strategy"] = name
    logger.info(f"  {name} scores: {scores}")
    return scores


# ── Main ablation study ────────────────────────────────────────────────────────

def run_ablation_study() -> pd.DataFrame:
    """
    Runs all strategies on the eval dataset and produces a comparison table.
    """
    questions = [s["question"] for s in EVAL_SAMPLES]
    ground_truths = [s["ground_truth"] for s in EVAL_SAMPLES]

    strategies = {}

    # 1. Naive RAG
    logger.info("Running Naive RAG...")
    naive_answers, naive_contexts = [], []
    for q in questions:
        try:
            ans, ctx = run_naive_rag(q)
        except Exception as e:
            ans, ctx = f"Error: {e}", []
        naive_answers.append(ans)
        naive_contexts.append(ctx)
    strategies["Naive RAG"] = (naive_answers, naive_contexts)

    # 2. Full Agentic GraphRAG
    logger.info("Running Full Agentic GraphRAG...")
    agentic_answers, agentic_contexts = [], []
    for q in questions:
        try:
            ans, ctx = run_agentic_rag(q)
        except Exception as e:
            ans, ctx = f"Error: {e}", []
        agentic_answers.append(ans)
        agentic_contexts.append(ctx)
    strategies["Full Agentic GraphRAG"] = (agentic_answers, agentic_contexts)

    # Evaluate each
    all_scores = []
    for name, (answers, contexts) in strategies.items():
        try:
            scores = evaluate_strategy(name, answers, contexts, questions, ground_truths)
            all_scores.append(scores)
        except Exception as e:
            logger.error(f"Evaluation failed for {name}: {e}")
            all_scores.append({"strategy": name, "error": str(e)})

    df = pd.DataFrame(all_scores).set_index("strategy")
    return df


# ── LLM-as-Judge evaluator ─────────────────────────────────────────────────────

def llm_judge_evaluate(question: str, answer: str, context: str) -> dict:
    """
    Custom LLM-as-Judge evaluation for a single answer.
    Returns scores for accuracy, completeness, and citation quality.
    """
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import JsonOutputParser

    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are an expert evaluator for RAG systems. Score the answer on:
- accuracy (0-1): Is the answer factually correct based on context?
- completeness (0-1): Does it fully answer the question?
- citation_quality (0-1): Are sources properly cited/referenced?
Respond ONLY with JSON: {{"accuracy": 0.0, "completeness": 0.0, "citation_quality": 0.0, "feedback": "..."}}"""),
        ("human", "Question: {q}\n\nContext: {ctx}\n\nAnswer: {ans}\n\nEvaluate:"),
    ])
    llm = get_llm(model_size="mini")
    chain = prompt | llm | JsonOutputParser()

    try:
        result = chain.invoke({"q": question, "ctx": context[:2000], "ans": answer})
        return result
    except Exception as e:
        return {"accuracy": 0.0, "completeness": 0.0, "citation_quality": 0.0, "feedback": str(e)}


# ── CLI runner ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*60)
    print("  Agentic GraphRAG — Evaluation & Ablation Study")
    print("="*60 + "\n")

    df = run_ablation_study()

    print("\n📊 RAGAS Evaluation Results:")
    print(df.to_string())

    # Save results
    os.makedirs("evaluation/results", exist_ok=True)
    df.to_csv("evaluation/results/ablation_results.csv")
    print("\n✅ Results saved to evaluation/results/ablation_results.csv")

    # Quick LLM-judge demo
    print("\n🔬 LLM-as-Judge Demo:")
    sample = EVAL_SAMPLES[0]
    answer, contexts = run_agentic_rag(sample["question"])
    context_str = "\n".join(contexts[:2])
    scores = llm_judge_evaluate(sample["question"], answer, context_str)
    print(json.dumps(scores, indent=2))
