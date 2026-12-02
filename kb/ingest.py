import argparse
import sqlite3
from pathlib import Path

from kb.config import Settings
from kb.corpus import read_corpus
from kb.models import ModelUnavailable
from kb.rag import build_rag


def main() -> None:
    parser = argparse.ArgumentParser(description="Index a directory of Markdown policy documents.")
    parser.add_argument("--docs", type=Path, default=Path("data/docs"))
    options = parser.parse_args()
    try:
        settings = Settings.from_env()
        chunks = read_corpus(options.docs)
        engine = build_rag(settings)
        added = engine.index.replace(chunks, engine.models.embed)
    except (OSError, ValueError, sqlite3.Error, ModelUnavailable) as error:
        parser.exit(1, f"Import failed: {error}\n")
    documents = {chunk.document_id for chunk in chunks}
    print(f"Indexed {len(documents)} documents and {len(chunks)} chunks ({added} new embeddings).")


if __name__ == "__main__":
    main()
