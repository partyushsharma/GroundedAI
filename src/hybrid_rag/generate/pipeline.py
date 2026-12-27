"""Evidence first. Only source text, never generated search hints, can be cited."""
import os
import re
from contextlib import nullcontext
from time import perf_counter

from hybrid_rag.generate.llm import configured_models, expand, generate
from hybrid_rag.guardrails.safety import HOSTILE, redact
from hybrid_rag.retrieve.search import Search, tokens


def terms(text):
    common = {"rbi", "india", "bank", "banks", "reserve", "master", "direction", "directions",
              "circular", "what", "which", "when", "how", "does", "according", "under", "specific", "related", "contains", "find", "required", "requirement", "require",
              "within", "regulation", "applicable", "prescribed", "regulatory", "regulations"}
    return {w.rstrip("s") for w in tokens([text])[0] if w not in common and len(w) > 1}


def excerpts(question, rows):
    words = terms(question)
    if not words:
        return []
    candidates = []
    for row in rows:
        clean = row["text"]
        boundaries = [0] + [m.end() for m in re.finditer(
            r"(?<!No\.)(?<!Mr\.)(?<!Rs\.)(?<=[.?!])\s+(?=[A-Z0-9(])", clean)] + [len(clean)]
        for i, start in enumerate(boundaries[:-1]):
            quote = clean[start:boundaries[i + 1]].strip()
            if i + 2 < len(boundaries):
                pair = clean[start:boundaries[i + 2]].strip()
                if len(pair) <= 780 and len(words & terms(pair)) > max(
                        len(words & terms(quote)), len(words & terms(clean[boundaries[i + 1]:boundaries[i + 2]]))):
                    quote = pair
            if not 20 <= len(quote) <= 900 or redact(quote) != quote:
                continue
            hits = len(words & terms(quote))
            if hits >= min(2, len(words)) and hits / len(words) >= .55:
                candidates.append((hits, row, quote))
    return sorted(candidates, key=lambda x: -x[0])


def citation(row, quote):
    meta = row["meta"]
    return dict(id=row["id"], pdf=meta["pdf_name"], page=meta["page_number"] + 1,
                issued=meta.get("issue_date"), version=meta.get("version_date"),
                circular=meta.get("circular_number"), quote=quote)


class Pipeline:
    def __init__(self, search, models=(), strategy="none", rerank=False, parents=False):
        self.search, self.models = search, models
        self.strategy, self.rerank, self.parents = strategy, rerank, parents

    @classmethod
    def load(cls, root, strategy="none", rerank=False, parents=False):
        search = Search(root, os.getenv("RAG_TENANT") or None, os.getenv("RAG_ROLES", "").split())
        return cls(search, configured_models(), strategy, rerank, parents)

    def ask(self, question, as_of=None):
        trace = nullcontext()
        if os.getenv("RAG_TRACE") == "1":
            from langfuse import get_client
            trace = get_client().start_as_current_observation(name="grounded-answer", as_type="span")
        with trace as span:
            start = perf_counter()
            result = self._answer(question, as_of)
            result["elapsed_ms"] = round((perf_counter() - start) * 1000, 1)
            if span is not None:
                span.update(metadata={k: result[k] for k in ("mode", "elapsed_ms", "abstained")})
            return result

    def _answer(self, question, as_of):
        result = dict(answer="I couldn't find enough supporting evidence in these documents.",
                      citations=[], abstained=True, mode="insufficient_evidence", retrieved_ids=[])
        if not question.strip() or HOSTILE.search(question):
            return dict(result, mode="blocked")
        question = redact(question.strip())
        queries = expand(question, self.strategy, self.models)
        ranks = self.search.rankings(queries, as_of)
        rows = self.search.select(question, ranks, rerank=self.rerank)
        if self.parents:
            rows = self.search.neighbors(rows, as_of)
        rows = [r for r in rows if not HOSTILE.search(r["text"])]
        result["retrieved_ids"] = [r["id"] for r in rows]
        if not rows and as_of:
            return dict(result, answer="No eligible dated passages were found for that date.")
        matches = excerpts(question, rows)
        if not matches:
            return result
        if self.models:
            answer = generate(question, rows, self.models)
            if answer is not None:
                if not answer.claims:
                    return result
                by_id = {row["id"]: row for row in rows}
                return dict(result, mode="generated", abstained=False,
                            answer=" ".join(f"{c.claim} [{n}]" for n, c in enumerate(answer.claims, 1)),
                            citations=[citation(by_id[c.id], c.quote) for c in answer.claims])
        _, row, quote = matches[0]
        return dict(result, mode="extractive", abstained=False, answer=" ".join(quote.split()) + " [1]",
                    citations=[citation(row, quote)])
