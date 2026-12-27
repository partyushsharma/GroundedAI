"""Compatibility entry point for the unified, explicit review workflow."""
from pathlib import Path

from hybrid_rag.evaluate.dataset import prepare

if __name__ == "__main__":
    print(prepare(Path(__file__).resolve().parents[2] / "data"))
