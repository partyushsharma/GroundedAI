"""GroundedAI command line entry point."""
import utils.clients
import utils.http_session
import utils.transport
import utils.session
import os
import sys

if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main():
    from hybrid_rag.cli import run
    run()
