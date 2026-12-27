# GroundedAI

GroundedAI searches a local collection of Reserve Bank of India documents. Ask a question, inspect a matching passage, then open the original PDF at the cited page. If the evidence is weak, the app declines to answer. The default mode runs locally after the embedding model is cached.

**Research prototype.** The available documents may omit later amendments or withdrawals. Check the source before relying on an answer. The evaluation questions are drafts awaiting human review.

## Run the app

From the repository root, use Python 3.12 and uv. The first build needs access to the BGE model or a populated Hugging Face cache. No provider key is required.

```bash
uv sync --locked --extra dev
uv run hybrid-rag prepare
uv run hybrid-rag build
uv run hybrid-rag serve --port 18763
```

Open [the app](http://127.0.0.1:18763) or [the API explorer](http://127.0.0.1:18763/docs). The service binds to the local machine. After building, use the last command to restart it. Set `HF_HUB_OFFLINE=1` to restrict model loading to the local cache.

Try the question “Where can I find the reporting instructions for insurance?” The cited passage is on page 1 of RBI/FED/2015-16/5. Check that the reference includes the full direction number and date.

```bash
uv run hybrid-rag ask "Where can I find the reporting instructions for insurance?"
uv run hybrid-rag ask "Where can I find the reporting instructions for insurance?" --as-of 2010-01-01
uv run python -m pytest -q
```

The second search should abstain. The collection has no eligible version for that date.

## The data and the review decision

The original download contained 55 files with PDF extensions. Sixteen were HTML access checks. The current searchable snapshot keeps 1,145 passages from 39 PDFs. Excluding those HTML pages also removed 60 of the 100 draft positive questions. The original exporter silently marked blank decisions as approved. The [old exports](window/data/legacy/README.md) remain available for audit. **Retire the old 91.3% recall claim**, including in earlier portfolio materials.

Start with the [review queue](window/data/golden/REVIEW.md). Each entry links to likely PDF pages. Seven draft quotes need repair, 33 match source text, and 14 questions are proposed negatives. A quote match alone cannot establish that an answer is complete or that a rule is still in force.

1. In [review_candidates.csv](window/data/golden/review_candidates.csv), find the numeric ID after `q-`. Check the source, answer, scope, exceptions and date. Set `review_status` to `Accept`, `Reject`, or `Revise` with corrected fields. Leave uncertain items blank. For separate supporting spans use `...` between exact excerpts from the same document.
2. In [unanswerable.jsonl](window/data/golden/unanswerable.jsonl), check the numeric ID after `u-`. Mark `Accept` only after checking the whole collection. The legacy value `Accepted` remains pending. Inspect **u-8** first. Page 20 of 165MD.PDF contains a relevant provisioning table.
3. Run `uv run hybrid-rag prepare` again. It validates decisions, rejects unsupported positive labels and rewrites the derived files. Edit only the two input files above. The approved exports are empty until someone explicitly reviews candidates.

The planned 180-question mix is 80 factoids, 20 exact identifiers, 35 multi-hop questions, 15 comparisons, 10 temporal questions and 20 negatives. No questions currently count toward that target. Add new candidates with unique IDs and check for overlap before evaluation. Reserve a separate reviewed sample for final testing.

## Development results

The following measurements use **33 mapped, unapproved questions**. Seven unmapped drafts were excluded from scoring and are listed in the report. The same questions informed development. These measurements do not estimate performance on unseen questions.

| BGE, Flat index | Recall@10 | nDCG@10 | MRR@10 |
|---|---:|---:|---:|
| Semantic search | 0.939 | 0.753 | 0.696 |
| BM25 keywords | 1.000 | 0.919 | 0.889 |
| Reciprocal rank fusion | 1.000 | 0.849 | 0.805 |
| Fusion with header metadata | 1.000 | 0.867 | 0.831 |
| Weighted fusion, 30% dense | 1.000 | 0.939 | 0.924 |
| Fusion with diversity filtering | 0.909 | 0.808 | 0.794 |

The default app selects up to eight diverse passages and applies an evidence threshold. On the 33 mapped drafts, it cited an expected passage 21 times, cited a different passage three times, declined seven times after retrieving a match and missed the expected passage twice. It declined 13 of the 14 proposed negatives. These are citation and retrieval checks. Human review is still needed to judge the answer itself.

[Full retrieval report](eval/results/provisional.json) · [Header experiment](eval/results/contextual.json) · [Answer outcomes](eval/results/provisional-answers.json)

```bash
uv run hybrid-rag benchmark --provisional --compare-indexes
uv run hybrid-rag evaluate --provisional
uv run hybrid-rag --index indexes/context build --contextual
uv run hybrid-rag --index indexes/context benchmark --provisional --output eval/results/contextual.json
```

Omit `--provisional` for approved questions. The commands stop if there are no approved, mapped positives. The reports record corpus and dataset hashes. Search time includes shared query embedding and both retrieval passes. It excludes fusion, reranking and generation. Local timings depend on hardware and concurrent work.

## Implementation map

| Path | Responsibility |
|---|---|
| [window/ingest](window/ingest) | PyMuPDF extracts pages, Docling handles difficult layouts and Tesseract provides OCR. Token splitting and MinHash plus Jaccard checks reduce repetition within each source. |
| [ingest/corpus.py](src/hybrid_rag/ingest/corpus.py) | Validates PDF headers, removes challenge pages, preserves original passage IDs and extracts circular numbers, issue dates and visible update dates. |
| [index/store.py](src/hybrid_rag/index/store.py) | Encodes passages and publishes a checksummed snapshot with a single current pointer. FAISS supports exact Flat search and approximate HNSW and IVF search. |
| [retrieve/search.py](src/hybrid_rag/retrieve/search.py) | Builds BM25 from the same rows, combines ranks or normalized scores, filters access and dates, optionally reranks, limits repetition and expands adjacent passages. |
| [generate/pipeline.py](src/hybrid_rag/generate/pipeline.py) | Selects excerpts, enforces evidence thresholds, returns page-level citations and reports abstentions. |
| [generate/llm.py](src/hybrid_rag/generate/llm.py) | Optional query rewrite, decomposition or HyDE, ordered model fallback, structured claims and exact quote validation. |
| [guardrails/safety.py](src/hybrid_rag/guardrails/safety.py) | Screens likely prompt injection and redacts common identifiers. Presidio is optional. |
| [evaluate](src/hybrid_rag/evaluate) | Validates labels, measures ranking and abstentions, diagnoses missed evidence, and supports optional judging and agreement checks. |
| [api](src/hybrid_rag/api) | Browser view, `GET /health`, `POST /ask` and hash-checked public PDF access through `GET /sources/{chunk_id}`. |
| [CLI](src/hybrid_rag/cli.py) · [tests](tests/test_system.py) | Reproducible commands and offline regression checks with small deterministic fixtures. |

The original Chroma experiment lives under `window/`. Chroma allows database-managed filtering. For this small collection, FAISS and a shared row table let us compare indexes while holding source IDs and filters constant. BM25 handles exact terminology. The current service does not load the archived Chroma, FAISS or partial model-generated context files.

## Operating notes

- **Source changes.** The standard build uses the tracked `window/data/processed/chunks_dedup.jsonl`. If PDFs change, rerun extraction and deduplication first. From `window/` using the root virtual environment, run `../.venv/bin/python scripts/phase1/run_naive_chunking.py --chunk-size 512` and then `../.venv/bin/python scripts/phase1/run_dedup.py`. This regenerates processed data and may change passage IDs. Use a separate copy for experiments. OCR requires Tesseract and Poppler. Tokenizer and Docling assets may need downloading. Return to the root, prepare labels, rebuild and restart.
- **Version limits.** A date filter excludes missing issue dates, later versions and known withdrawals. It cannot reconstruct an older edition from an amended PDF. Header dates are automatic. There is no complete withdrawal registry. Optional `window/data/source_metadata.json` maps exact filenames to overrides such as `{"example.pdf":{"issue_date":"2021-01-01","withdrawn_on":"2025-01-01"}}`. Rebuild after edits.
- **Experiments.** Use separate paths such as `uv run hybrid-rag --index indexes/e5 build --model e5 --kind hnsw`. Nomic supports `--model nomic --dim 128`, 256 or 768 and loads pinned custom model code. Pass the same `--index` before subsequent commands. Use `--output` to keep reports separate. The header experiment indexes metadata alongside text but only original passages are eligible for citations.
- **Serving options.** Use `--parents` for adjacent passages from the same PDF or `--rerank` for the BGE cross-encoder. Reranking up to 100 candidates can be slow on CPU. The app is for local, single-operator use. Optional tenant and role filters are server settings. They do not provide authentication. Use `tenant_id` and `acl` such as `{"roles":["audit"]}` in metadata and set `RAG_TENANT` and space-separated `RAG_ROLES`. Restricted PDFs cannot be opened through the public source endpoint.
- **Cloud generation.** Leave `RAG_MODELS` empty to keep answers local. To enable providers, put comma-separated LiteLLM model IDs in the desired fallback order and matching keys in a private `.env`. Supported provider prefixes include `groq/`, `gemini/` and `openrouter/`. Choose models that support JSON responses. Optional `--strategy rewrite`, `multi` or `hyde` adds searches. Requests may send questions and excerpts to each provider and incur costs. Never send confidential data. Quote validation checks that words exist in context. It cannot prove the generated interpretation.
- **Privacy and tracing.** `RAG_PRESIDIO=1` enables additional entity detection. Pattern and model checks can miss private information or hostile instructions. `RAG_TRACE=1` enables a Langfuse span with mode, elapsed time and abstention metadata when the client is configured. Keep telemetry disabled unless approved for the data.
- **Optional grading.** `evaluate --judge MODEL --labels labels.json` accepts a LiteLLM judge and a JSON map of question IDs to human correctness labels such as `{"q-20":true}`. Score the same responses when measuring agreement. Cohen's kappa is undefined for some label distributions. `--ragas-model MODEL` uses an OpenAI-compatible client for faithfulness against cited quotes. These options require credentials and may incur charges. Judge agreement requires independent human labels.

## License

MIT
