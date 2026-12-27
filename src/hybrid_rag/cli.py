"""CLI for the supported offline workflow and optional provider integrations."""
import argparse
import asyncio
import json
from datetime import date
from pathlib import Path

from dotenv import load_dotenv


def run():
    load_dotenv(Path(".env"))
    parser = argparse.ArgumentParser(prog="hybrid-rag")
    parser.add_argument("--data", type=Path, default=Path("window/data"))
    parser.add_argument("--index", type=Path, default=Path("indexes/bge"))
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    build_cmd = commands.add_parser("build")
    build_cmd.add_argument("--model", choices=["bge", "e5", "nomic"], default="bge")
    build_cmd.add_argument("--dim", type=int)
    build_cmd.add_argument("--kind", choices=["flat", "hnsw", "ivf"], default="flat")
    build_cmd.add_argument("--contextual", action="store_true")
    ask = commands.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--as-of", type=date.fromisoformat)
    serve = commands.add_parser("serve")
    serve.add_argument("--port", type=int, default=8000)
    bench = commands.add_parser("benchmark")
    bench.add_argument("--compare-indexes", action="store_true")
    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--judge")
    evaluate.add_argument("--ragas-model")
    evaluate.add_argument("--labels", type=Path)
    for cmd in [ask, serve, evaluate]:
        cmd.add_argument("--parents", action="store_true")
        cmd.add_argument("--strategy", choices=["none", "rewrite", "multi", "hyde"], default="none")
    for cmd in [ask, serve, evaluate, bench]:
        cmd.add_argument("--rerank", action="store_true")
    for cmd in [bench, evaluate]:
        cmd.add_argument("--provisional", action="store_true")
        cmd.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "prepare":
            from hybrid_rag.evaluate.dataset import prepare
            result = prepare(args.data)
        elif args.command == "build":
            from hybrid_rag.index.store import build
            result = build(args.data, args.index, args.model, args.kind, args.dim, args.contextual)
        elif args.command == "benchmark":
            from hybrid_rag.evaluate.ablation import benchmark
            output = args.output or Path("eval/results") / ("provisional.json" if args.provisional else "reviewed.json")
            result = benchmark(args.data, args.index, output, args.provisional, args.rerank, args.compare_indexes)
        else:
            from hybrid_rag.generate.pipeline import Pipeline
            engine = Pipeline.load(args.index, args.strategy, args.rerank, args.parents)
            from hybrid_rag.ingest.corpus import check_corpus
            check_corpus(args.data, engine.search)
            if args.command == "ask":
                result = engine.ask(args.question, args.as_of)
            elif args.command == "serve":
                import uvicorn
                from hybrid_rag.api.main import create_app
                uvicorn.run(create_app(engine, args.data), host="127.0.0.1", port=args.port)
                return
            else:
                from hybrid_rag.evaluate.answers import evaluate_answers
                result = asyncio.run(evaluate_answers(engine, args))
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
