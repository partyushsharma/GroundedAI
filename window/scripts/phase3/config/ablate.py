# This script will:
# Take a config file path (or run all configs in configs/).
# Load the golden set.
# For each config:
# - Instantiate the pipeline.
# - For each question, run retrieve() to get top‑k IDs.
# - Compute metrics using your retrieval_metrics module.
# - Store results.
# - Append to a master results CSV.
# - Optionally generate a Markdown table. 

#!/usr/bin/env python
import json
import sys
import argparse
from pathlib import Path
import pandas as pd
import logging
import time
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[2]

sys.path.append(str(SCRIPT_DIR))
sys.path.append(str(SCRIPT_DIR.parent))
sys.path.append(str(PROJECT_ROOT))

from config_loader import load_config
from retrieval_pipeline import RetrievalPipeline
from scripts.phase2.retrieval_eval.retrieval_metrics import evaluate_retrieval

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

GOLDEN_FILE = Path("data/golden/golden_set_with_unanswerable.jsonl")
RESULTS_CSV = Path("data/ablation_results.csv")
RESULTS_MD = Path("README.md")  # or separate table file

def expand_gold_to_parents(gold_child_ids: list[int], parent_map: dict) -> list[int]:
    """Map gold child chunk IDs to parent document IDs."""
    child_to_parent = parent_map["child_to_parent"]
    parent_ids = set()
    for cid in gold_child_ids:
        entry = child_to_parent.get(str(cid))
        if entry:
            parent_ids.add(entry["parent_id"])
    return list(parent_ids)

def run_experiment(config_path: Path):
    config = load_config(config_path)
    logger.info(f"Running experiment: {config.experiment_name}")

    # 1. Load golden set (skip unanswerable for retrieval metrics)
    questions = []
    with open(GOLDEN_FILE, 'r', encoding='utf-8') as f:
        for line in f:
            q = json.loads(line)
            if not q.get('is_unanswerable', False):
                questions.append(q)
    if not questions:
        raise ValueError("No approved questions. Run hybrid-rag prepare first.")
    logger.info(f"Loaded {len(questions)} answerable questions")

    # 2. Initialize pipeline (must come before the retrieval loop)
    pipeline = RetrievalPipeline(config)

    parent_map = None
    if getattr(config, "use_parent_document", False):
        map_path = Path("data/indexes/parent_child_map.json")
        if map_path.exists():
            with open(map_path, "r", encoding="utf-8") as f:
                parent_map = json.load(f)

    # 3. Run retrieval for each question, collecting latencies
    results = []
    golds = []
    latencies = []

    for idx, q in enumerate(questions):
        gold_ids = q.get('gold_chunk_ids', [])
        if not gold_ids:
            continue

        if parent_map:
            gold_ids = expand_gold_to_parents(gold_ids, parent_map)

        start = time.perf_counter()

        if hasattr(pipeline, "retrieve_with_latency"):
            # Detailed per-stage timing
            result = pipeline.retrieve_with_latency(
                q['question'], k=config.retrieve_k
            )
            retrieved_ids = result["retrieved_ids"]
            latencies.append(result["retrieval_ms"] + result["rerank_ms"])
        else:
            # Fallback: just time the total call
            retrieved_ids = pipeline.retrieve(q['question'], k=config.retrieve_k)
            latencies.append((time.perf_counter() - start) * 1000)

        results.append({'query_id': idx, 'retrieved_ids': retrieved_ids})
        golds.append({'query_id': idx, 'gold_ids': gold_ids})

    # 4. Compute metrics
    metrics = evaluate_retrieval(results, golds, config.k_values)
    metrics['experiment_name'] = config.experiment_name
    metrics['description'] = config.description

    if latencies:
        p95_latency = float(np.percentile(latencies, 95))
        median_latency = float(np.median(latencies))
        metrics["p95_latency_ms"] = round(p95_latency, 1)
        metrics["median_latency_ms"] = round(median_latency, 1)
        metrics["mean_latency_ms"] = round(float(np.mean(latencies)), 1)
    else:
        # No queries ran — leave latency columns blank so CSV stays consistent
        metrics["p95_latency_ms"] = None
        metrics["median_latency_ms"] = None
        metrics["mean_latency_ms"] = None

    # 5. Record in CSV
    df = pd.DataFrame([metrics])
    if RESULTS_CSV.exists():
        existing = pd.read_csv(RESULTS_CSV)
        # Replace old entry with same experiment name (allows re-runs)
        existing = existing[existing['experiment_name'] != config.experiment_name]
        df = pd.concat([existing, df], ignore_index=True)
    df.to_csv(RESULTS_CSV, index=False)
    logger.info(f"Results appended to {RESULTS_CSV}")

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Run ablation experiments")
    parser.add_argument('--config', type=str, help="Path to a single YAML config file")
    parser.add_argument('--all', action='store_true', help="Run all configs in scripts/phase3/config/")
    args = parser.parse_args()
    
    if args.config:
        config_path = Path(args.config)
        # If the path doesn't exist as given (relative to cwd), try a series
        # of fallback base directories so common invocation styles all work:
        #   hybrid_rrf.yaml                  → SCRIPT_DIR/hybrid_rrf.yaml
        #   phase3/config/hybrid_rrf.yaml     → PROJECT_ROOT/scripts/phase3/...
        #   scripts/phase3/configs/... (typo) → SCRIPT_DIR / sweep_rerank_25.yaml
        if not config_path.exists():
            fallbacks = [
                SCRIPT_DIR / config_path.name,
                SCRIPT_DIR / config_path,
                PROJECT_ROOT / "scripts" / config_path,
                PROJECT_ROOT / config_path,
            ]
            if "configs" in str(config_path):
                corrected = Path(str(config_path).replace("configs", "config"))
                fallbacks.extend([
                    corrected,
                    PROJECT_ROOT / corrected,
                    SCRIPT_DIR / corrected.name
                ])
            for candidate in fallbacks:
                if candidate.exists():
                    config_path = candidate
                    break

        if not config_path.exists():
            logger.error(f"Config file not found: {args.config} (searched in {SCRIPT_DIR})")
            sys.exit(1)

        run_experiment(config_path)
    elif args.all:
        for config_path in SCRIPT_DIR.glob("*.yaml"):
            run_experiment(config_path)
    else:
        print("Please specify --config or --all")
        sys.exit(1)

if __name__ == "__main__":
    main()