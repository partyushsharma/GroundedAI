"""Audit retrieval, abstention, citation and optional model judgments separately."""
import json
import math
from collections import Counter
from pathlib import Path

from pydantic import BaseModel, StrictBool

from hybrid_rag.evaluate.ablation import questions
from hybrid_rag.generate.llm import complete
from hybrid_rag.guardrails.safety import redact
from hybrid_rag.ingest.corpus import check_corpus, digest


class Verdict(BaseModel):
    correct: StrictBool


def kappa(pairs):
    if not pairs:
        return None
    n = len(pairs)
    a = sum(x for x, _ in pairs) / n
    b = sum(y for _, y in pairs) / n
    expected = a * b + (1 - a) * (1 - b)
    observed = sum(x == y for x, y in pairs) / n
    return (observed - expected) / (1 - expected) if expected < 1 else None


def classify(q, result):
    if q["is_unanswerable"]:
        return "abstained" if result["abstained"] else "answered_negative"
    gold = set(q["gold_chunk_ids"])
    if not gold.intersection(result["retrieved_ids"]):
        return "retrieval_miss"
    if result["abstained"]:
        return "abstained_positive"
    if not gold.intersection(c["id"] for c in result["citations"]):
        return "different_citation"
    return "cited_gold_chunk"


async def evaluate_answers(engine, args):
    summary, items = questions(args.data, args.provisional)
    check_corpus(args.data, engine.search)
    labels = json.loads(args.labels.read_text()) if args.labels else {}
    if any(type(v) is not bool for v in labels.values()):
        raise ValueError("Labels must be JSON booleans by question ID")
    metric = None
    if args.ragas_model:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import Faithfulness
        metric = Faithfulness(llm=llm_factory(args.ragas_model, client=AsyncOpenAI()))
    outcomes, pairs = [], []
    for q in items:
        if not (q["is_unanswerable"] or q["gold_chunk_ids"]):
            continue
        result = engine.ask(q["question"])
        outcome = dict(id=q["id"], outcome=classify(q, result), mode=result["mode"],
                       cited=[c["id"] for c in result["citations"]], response_hash=digest(result["answer"]))
        evidence = [c["quote"] for c in result["citations"]]
        if args.judge:
            verdict = complete(
                'Does the response match the reference and have supporting evidence? '
                'An empty reference requires abstention. Return {"correct":true} or {"correct":false}.',
                dict(question=redact(q["question"]), reference=redact(q["answer"]),
                     response=result["answer"], evidence=evidence), Verdict.model_validate, [args.judge])
            outcome["judge"] = verdict.correct if verdict else None
            if verdict and q["id"] in labels:
                pairs.append((verdict.correct, labels[q["id"]]))
        if metric and evidence:
            score = await metric.ascore(user_input=redact(q["question"]), response=result["answer"],
                                        retrieved_contexts=evidence)
            outcome["faithfulness"] = score.value if math.isfinite(score.value) else None
        outcomes.append(outcome)
    report = dict(provisional=args.provisional, review=summary, dataset=digest(items),
                  corpus=engine.search.manifest["corpus"], counts=dict(Counter(o["outcome"] for o in outcomes)),
                  judge=args.judge, paired_labels=len(pairs), kappa=kappa(pairs), items=outcomes)
    name = "provisional-answers.json" if args.provisional else "reviewed-answers.json"
    path = args.output or Path("eval/results") / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n")
    return report["counts"]
