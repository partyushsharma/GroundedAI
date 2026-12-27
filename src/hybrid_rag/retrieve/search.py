"""Hybrid search over a single snapshot. Use positions internally, stable IDs externally."""
from collections import Counter, defaultdict
from datetime import date
from functools import cached_property

import numpy as np

from hybrid_rag.index.store import Encoder, open_snapshot
import bm25s


def allowed(meta, as_of=None, tenant=None, roles=()):
    if meta.get("tenant_id") is not None and meta["tenant_id"] != tenant:
        return False
    acl = meta.get("acl")
    if acl is not None:
        if not isinstance(acl, dict) or set(acl) != {"roles"} or not isinstance(acl["roles"], list):
            return False
        if not any(isinstance(role, str) and role in roles for role in acl["roles"]):
            return False
    issued, withdrawn = meta.get("issue_date"), meta.get("withdrawn_on")
    when = as_of or date.today()
    if as_of and not issued:
        return False
    version = meta.get("version_date")
    if version and date.fromisoformat(version) > when:
        return False
    if issued and date.fromisoformat(issued) > when:
        return False
    if withdrawn:
        return when < date.fromisoformat(withdrawn)
    return not (meta.get("is_superseded") or meta.get("superseded_by"))


def fuse(rankings, method="rrf", alpha=.5, rrf_k=60):
    scores = defaultdict(float)
    for name, ranking in rankings:
        if not ranking or method in ("dense", "sparse") and name != method:
            continue
        high, low = ranking[0][1], ranking[-1][1]
        for rank, (pos, value) in enumerate(ranking, start=1):
            if method == "weighted":
                weight = alpha if name == "dense" else 1 - alpha
                scores[pos] += weight * ((value - low) / (high - low) if high > low else 1)
            else:
                scores[pos] += 1 / (rrf_k + rank)
    return sorted(scores, key=scores.get, reverse=True)


def diversify(order, rows, vectors, k, cap=2, relevance=.8):
    """MMR with rank-based relevance and incremental cosine redundancy."""
    remaining = list(order)
    redundancy = defaultdict(float)
    rank = {pos: i for i, pos in enumerate(order)}
    counts = Counter()
    chosen = []
    while remaining and len(chosen) < k:
        best = max(remaining, key=lambda i: relevance / (1 + rank[i] / 5)
                   - (1 - relevance) * redundancy[i])
        chosen.append(best)
        counts[rows[best]["meta"]["pdf_name"]] += 1
        remaining = [i for i in remaining if i != best and counts[rows[i]["meta"]["pdf_name"]] < cap]
        for i, similarity in zip(remaining, vectors[remaining] @ vectors[best]):
            redundancy[i] = max(redundancy[i], float(similarity))
    return chosen


def tokens(texts):
    return bm25s.tokenize(texts, stopwords="english", return_ids=False, show_progress=False)


class Search:
    def __init__(self, root, tenant=None, roles=()):
        self.manifest, self.rows, self.vectors, self.index = open_snapshot(root)
        self.encoder = Encoder(self.manifest["model"], self.manifest["dim"])
        self.tenant, self.roles = tenant, roles
        self.bm = bm25s.BM25()
        self.bm.index(tokens([r.get("search_text", r["text"]) for r in self.rows]), show_progress=False)

    @cached_property
    def reranker(self):
        from sentence_transformers import CrossEncoder
        return CrossEncoder("BAAI/bge-reranker-v2-m3", device="cpu")

    def rankings(self, queries, as_of=None, depth=100):
        eligible = {i for i, row in enumerate(self.rows)
                    if allowed(row["meta"], as_of, self.tenant, self.roles)}
        if not eligible:
            return []
        vectors = self.encoder.encode(queries, query=True)
        # Overfetch by excluded count so private records cannot crowd out public hits.
        scores, positions = self.index.search(vectors, min(len(self.rows), depth + len(self.rows) - len(eligible)))
        rankings = []
        for ids, values, words in zip(positions, scores, tokens(queries)):
            dense = [(int(i), float(s)) for i, s in zip(ids, values) if i in eligible]
            rankings.append(("dense", dense[:depth]))
            if words:
                sparse = self.bm.get_scores(words)
                order = np.argsort(-sparse, kind="stable")
                rankings.append(("sparse", [(int(i), float(sparse[i])) for i in order
                                             if sparse[i] > 0 and i in eligible][:depth]))
        return rankings

    def select(self, question, rankings, k=8, method="rrf", alpha=.5, rerank=False, diverse=True, rrf_k=60):
        order = fuse(rankings, method, alpha, rrf_k)[:100]
        if order and rerank:
            scores = self.reranker.predict([(question, self.rows[i]["text"]) for i in order])
            order = [order[i] for i in np.argsort(-np.atleast_1d(scores), kind="stable")]
        if diverse:
            order = diversify(order, self.rows, self.vectors, k)
        return [self.rows[i] for i in order[:k]]


    def neighbors(self, hits, as_of):
        """Expand one passage each way without crossing a document or access boundary."""
        positions = {r["id"]: i for i, r in enumerate(self.rows)}
        expanded = {r["id"]: r for r in hits}
        for hit in hits:
            i = positions[hit["id"]]
            for j in (i - 1, i + 1):
                if not 0 <= j < len(self.rows):
                    continue
                row = self.rows[j]
                if row["meta"]["pdf_name"] != hit["meta"]["pdf_name"]:
                    continue
                if allowed(row["meta"], as_of, self.tenant, self.roles):
                    expanded[row["id"]] = row
        return list(expanded.values())
