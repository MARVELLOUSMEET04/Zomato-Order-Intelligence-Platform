"""Rebuild the Part D collection from scratch; run from the repository root."""
import json
from app.retrieval import build_index

if __name__ == "__main__":
    print(json.dumps(build_index(), indent=2))
