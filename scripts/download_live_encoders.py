"""Optional one-time pre-download script for live custom-text HuggingFace encoders.

Run from ``task-prediction/``:
    python scripts/download_live_encoders.py            # all 3 encoders (~4.7 GB)
    python scripts/download_live_encoders.py --bge-only # BGE only (~418 MB)
"""

from __future__ import annotations

import argparse
from huggingface_hub import snapshot_download

ENCODERS = [
    ("BAAI/bge-base-en-v1.5", "~418 MB — required by Logistic Regression Ensemble + Linear SVM Ensemble"),
    ("Qwen/Qwen3-Embedding-0.6B", "~1.2 GB — required by Linear SVM Ensemble"),
    ("Alibaba-NLP/gte-Qwen2-1.5B-instruct", "~3.1 GB — required by Linear SVM Ensemble"),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-download HuggingFace embedding encoders locally.")
    parser.add_argument("--bge-only", action="store_true", help="Only download BAAI/bge-base-en-v1.5 (~418 MB).")
    args = parser.parse_args()

    targets = ENCODERS[:1] if args.bge_only else ENCODERS
    for repo_id, desc in targets:
        print(f"\nDownloading {repo_id} ({desc}) ...", flush=True)
        path = snapshot_download(repo_id=repo_id)
        print(f"Cached at: {path}", flush=True)

    print("\nAll requested encoders are cached locally. Restart uvicorn to use them for live custom text.")


if __name__ == "__main__":
    main()
