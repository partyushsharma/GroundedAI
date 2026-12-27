"""Measure only mapped questions, explicitly reporting coverage and review state."""
import json
from time import perf_counter

import numpy as np

from hybrid_rag.evaluate.dataset import prepare
from hybrid_rag.evaluate.retrieval_metrics import compute_all_metrics
from hybrid_rag.ingest.corpus import check_corpus, digest, jsonl
from hybrid_rag.retrieve.search import Search

CONFIGS = {"dense": dict(method="dense"), "sparse": dict(method="sparse"),
           "rrf": {}, "rrf_10": dict(rrf_k=10), "rrf_100": dict(rrf_k=100), "diverse": dict(diverse=True),
           **{f"weighted_{a}": dict(method="weighted", alpha=a) for a in (.3, .5, .7)}}


def questions(data, provisional):
    summary = prepare(data)
    name = "provisional" if provisional else "golden_set_with_unanswerable"
    items = jsonl(data / "golden" / (name + ".jsonl"))
    if not any(q["gold_chunk_ids"] for q in items):
        raise ValueError("No mapped approved questions. Review the candidates or use --provisional for development.")
    return summary, items


def benchmark(data, root, output, provisional=False, rerank=False, compare_indexes=False):
    summary, items = questions(data, provisional)
    search = Search(root)
    check_corpus(data, search)
    queries = [q for q in items if q["gold_chunk_ids"]]
    configs = dict(CONFIGS)
    if rerank:
        configs["reranked"] = dict(rerank=True)
    results = {}
    indexes = {search.manifest["kind"]: search.index}
    if compare_indexes:
        from hybrid_rag.index.store import make_index
        for kind in ("flat", "ivf", "hnsw"):
            if kind not in indexes:
                indexes[kind] = make_index(search.vectors, kind)
    for kind, search.index in indexes.items():
        metrics = {name: [] for name in configs}
        times = []
        for q in queries:
            start = perf_counter()
            ranks = search.rankings([q["question"]])
            times.append((perf_counter() - start) * 1000)
            for name, options in configs.items():
                rows = search.select(q["question"], ranks, k=10, **{"diverse": False, **options})
                scores = compute_all_metrics([r["id"] for r in rows], q["gold_chunk_ids"], [10])
                scores["mrr@10"] = scores.pop("mrr")
                metrics[name].append(scores)
        results[kind] = dict(shared_search_p95_ms=round(float(np.percentile(times, 95)), 2),
                             metrics={name: {key: round(float(np.mean([m[key] for m in runs])), 5)
                                             for key in runs[0]} for name, runs in metrics.items()})
    report = dict(provisional=provisional, review=summary, measured=len(queries),
                  unmapped=[q["id"] for q in items if not q["is_unanswerable"] and not q["gold_chunk_ids"]],
                  dataset=digest(items), corpus=search.manifest["corpus"], model=search.manifest["model"],
                  dim=search.vectors.shape[1], contextual=search.manifest["contextual"], results=results)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    return report
