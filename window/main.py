"""Run the repository CLI from the original window directory."""
import os
from pathlib import Path

from hybrid_rag import main

if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parents[1])
    main()
