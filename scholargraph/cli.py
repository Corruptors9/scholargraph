from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .common import ROOT, write_json


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="ScholarGraph: corpus, graph retrieval, and grounded scholarly QA")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="Rebuild papers, chunks and evidence graph from preserved sources")
    commands.add_parser("download-model", help="Pin and download the multilingual embedding model")
    commands.add_parser("download-reranker", help="Download the pinned multilingual BGE cross-encoder")
    index = commands.add_parser("index", help="Build dense or LSA indexes")
    index.add_argument("--encoder", choices=("sbert", "lsa"), default="sbert")
    commands.add_parser("health", help="Check the configured LLM without printing secrets")
    for name in ("search", "ask"):
        command = commands.add_parser(name)
        command.add_argument("query")
        command.add_argument("--encoder", choices=("sbert", "lsa"), default="sbert")
        from .retrieval import METHODS
        from .optimization import OPT_METHODS
        command.add_argument("--method", default="optimized" if name == "search" else "graph", choices=METHODS + OPT_METHODS)
        command.add_argument("--output", type=Path)
        command.add_argument("--intent-mode", choices=("rules", "llm"), default="rules")
        command.add_argument("--intent-llm-mode", choices=("auto", "live", "replay"),
                             help="Intent response mode; defaults to ask's --llm-mode or auto for search")
        if name == "search":
            command.add_argument("--top-k", type=int, default=10)
            command.add_argument("--budget", type=int)
        else:
            command.add_argument("--llm-mode", choices=("auto", "live", "replay"), default="auto")
    intent = commands.add_parser("intent", help="Inspect a rule or LLM search intent without retrieving papers")
    intent.add_argument("query")
    intent.add_argument("--mode", choices=("rules", "llm"), default="rules")
    intent.add_argument("--llm-mode", choices=("auto", "live", "replay"), default="auto")
    intent.add_argument("--encoder", choices=("sbert", "lsa"), default="lsa")
    intent.add_argument("--output", type=Path)
    serve = commands.add_parser("serve", help="Start the local research demo")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument("--encoder", choices=("sbert", "lsa"), default="sbert")
    evaluate = commands.add_parser("evaluate", help="Run the fixed retrieval benchmark and paired comparisons")
    evaluate.add_argument("--encoder", choices=("sbert", "lsa"), default="sbert")
    evaluate.add_argument("--label", action="store_true", help="Create blinded LLM-assisted relevance labels (API calls)")
    evaluate.add_argument("--qa", action="store_true", help="Generate and judge paired QA answers (API calls)")
    evaluate.add_argument("--human-labels", type=Path, help="Import a completely graded review CSV into a separate reviewed run")
    evaluate.add_argument("--llm-mode", choices=("auto", "live", "replay"), default="auto")
    commands.add_parser("verify", help="Check research provenance, spans, graph IDs and index bytes")
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            from .corpus import build_corpus
            summary = build_corpus()
            result = {k: v for k, v in summary.items() if k not in ("input_sha256", "outputs_sha256")}
        elif args.command == "download-model":
            from .embeddings import download_model
            result = download_model()
        elif args.command == "download-reranker":
            from .reranking import download_reranker
            result = download_reranker()
        elif args.command == "index":
            from .embeddings import build_index
            result = build_index(backend=args.encoder)
        elif args.command == "health":
            from .generation import LLMClient
            result = LLMClient().health()
        elif args.command in ("search", "ask", "serve", "evaluate", "intent"):
            from .retrieval import Retriever
            retriever = Retriever(backend=args.encoder)
            if args.command == "serve":
                from .web import serve
                serve(retriever, port=args.port)
                return 0
            if args.command == "evaluate":
                from .evaluation import run_evaluation
                result = run_evaluation(retriever, label=args.label, qa=args.qa, llm_mode=args.llm_mode, human_labels=args.human_labels)
            elif args.command == "intent":
                from .intent_understanding import understand
                result = {"query": args.query, "intent": understand(retriever, args.query, mode=args.mode, llm_mode=args.llm_mode)}
            else:
                from .intent_understanding import bind_intent
                active = bind_intent(retriever, args.query, mode=args.intent_mode,
                                     llm_mode=args.intent_llm_mode or getattr(args, "llm_mode", "auto"))
                if args.command == "search":
                    result = active.search(args.query, method=args.method, top_k=args.top_k, candidate_budget=args.budget)
                else:
                    from .generation import ask
                    result = ask(active, args.query, method=args.method, llm_mode=args.llm_mode)
            if getattr(args, "output", None):
                write_json(args.output, result)
        else:
            from .verification import verify
            result = verify()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError, ImportError) as exc:
        print("ERROR: " + str(exc), file=sys.stderr)
        return 2
