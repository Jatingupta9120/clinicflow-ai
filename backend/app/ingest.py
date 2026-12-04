"""Load documents from a folder into pgvector: python -m app.ingest ../sample_docs"""

import sys
from pathlib import Path

from . import rag
from .embeddings import get_embedder


def main(folder: str) -> None:
    rag.init_schema()
    embedder = get_embedder()
    files = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in (".pdf", ".md", ".txt"))
    if not files:
        sys.exit(f"No .pdf, .md or .txt files in {folder}")
    for path in files:
        count = rag.ingest_document(path.name, path.read_bytes(), embedder)
        print(f"{path.name}: {f'{count} chunks' if count else 'unchanged'}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "../sample_docs")
