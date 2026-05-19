"""
main.py
────────
CLI entry point for running queries directly from the terminal.

Usage:
    python main.py "What are the key findings in the research?"
    python main.py "Compare the methodologies" --session my-session
"""

import argparse
import json
import sys
from graph.workflow import run_query

def main():
    parser = argparse.ArgumentParser(description="Agentic GraphRAG CLI")
    parser.add_argument("query", help="Your question")
    parser.add_argument("--session", default="cli-default", help="Session ID")
    parser.add_argument("--json", action="store_true", help="Output raw JSON")
    args = parser.parse_args()

    print(f"\n🔍 Query: {args.query}\n{'─'*60}")
    result = run_query(args.query, session_id=args.session)

    if args.json:
        print(json.dumps(result, indent=2, default=str))
        return

    print(f"\n✅ Answer (confidence: {result['confidence']:.0%}, iterations: {result['iteration']}):\n")
    print(result["final_answer"])

    if result.get("sources"):
        print(f"\n📎 Sources ({len(result['sources'])}):")
        for i, src in enumerate(result["sources"][:5]):
            print(f"  [{i+1}] {src.get('title','?')} ({src.get('source_type','?')}) — score: {src.get('relevance_score',0):.2f}")

if __name__ == "__main__":
    main()
