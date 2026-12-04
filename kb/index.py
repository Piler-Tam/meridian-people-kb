import json
import re
import sqlite3
from collections.abc import Callable, Sequence
from contextlib import closing
from datetime import date
from hashlib import sha256
from pathlib import Path

import numpy as np

from kb.config import EMBEDDING_MODEL, Role, SearchMode
from kb.corpus import Chunk

CANDIDATES = 20
CONTEXT_SIZE = 5
RRF_K = 60
KEYWORD = re.compile(r"[a-z0-9]+")
STOP_WORDS = frozenset("a am an and are as at be by can do does for from how i if in is it me my of on or our should the to was what when where which who will with would you your".split())

SCHEMA = """
CREATE TABLE IF NOT EXISTS revision (
    id INTEGER PRIMARY KEY CHECK (id = 1), value INTEGER NOT NULL, embedding_space TEXT
);
INSERT OR IGNORE INTO revision (id, value) VALUES (1, 0);
CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY, document_id TEXT NOT NULL, title TEXT NOT NULL,
    section TEXT NOT NULL, audience TEXT NOT NULL CHECK (audience IN ('employee', 'hr')),
    body TEXT NOT NULL, embedding_key TEXT NOT NULL, embedding BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_versions (
    document_id TEXT PRIMARY KEY,
    policy_id TEXT NOT NULL,
    effective_from TEXT,
    UNIQUE (policy_id, effective_from)
);
CREATE VIRTUAL TABLE IF NOT EXISTS employee_fts USING fts5(
    id UNINDEXED, title, section, body, tokenize = 'porter unicode61'
);
CREATE VIRTUAL TABLE IF NOT EXISTS hr_fts USING fts5(
    id UNINDEXED, title, section, body, tokenize = 'porter unicode61'
);
"""

ACTIVE_VERSIONS = """
    SELECT document_id FROM (
        SELECT document_id, ROW_NUMBER() OVER (
            PARTITION BY policy_id ORDER BY effective_from DESC
        ) AS version_rank
        FROM policy_versions WHERE effective_from IS NULL OR effective_from <= :as_of
    ) WHERE version_rank = 1
"""


def unit_vector(values: Sequence[float]) -> np.ndarray:
    vector = np.asarray(values, dtype="<f4")
    norm = np.linalg.norm(vector)
    if vector.ndim != 1 or not np.isfinite(norm) or norm == 0:
        raise ValueError("Expected a finite, nonzero embedding vector.")
    return vector / norm


def _keyword_query(question: str) -> str:
    terms = dict.fromkeys(KEYWORD.findall(question.lower()))
    return " OR ".join(f'"{term}"' for term in terms if term not in STOP_WORDS)


class Index:
    def __init__(self, path: Path, embedding_space: str = EMBEDDING_MODEL):
        self.path = path
        self.embedding_space = embedding_space

    def _read(self) -> sqlite3.Connection:
        connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True)
        connection.row_factory = sqlite3.Row
        return connection

    def replace(self, chunks: list[Chunk], embed: Callable[[list[str]], list[list[float]]]) -> int:
        """Publish a full corpus snapshot once all required embeddings are available."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
            # Keep initialization and publication separate from the remote calls.
            connection.executescript(SCHEMA)
            connection.execute("BEGIN")
            revision = connection.execute("SELECT value FROM revision").fetchone()[0]
            cached = dict(connection.execute("SELECT DISTINCT embedding_key, embedding FROM chunks"))
            connection.commit()

            keys = [
                sha256(f"{self.embedding_space}\0{chunk.embedding_text}".encode()).hexdigest()
                for chunk in chunks
            ]
            missing = {key: chunk.embedding_text for key, chunk in zip(keys, chunks) if key not in cached}
            pending = list(missing.items())
            for start in range(0, len(pending), 32):
                batch = pending[start : start + 32]
                vectors = embed([source for _, source in batch])
                for (key, _), vector in zip(batch, vectors, strict=True):
                    cached[key] = unit_vector(vector).tobytes()

            with connection:
                connection.execute("BEGIN IMMEDIATE")
                if connection.execute("SELECT value FROM revision").fetchone()[0] != revision:
                    raise ValueError("Corpus changed during import. Run the import again.")
                connection.execute("DELETE FROM employee_fts")
                connection.execute("DELETE FROM hr_fts")
                connection.execute("DELETE FROM chunks")
                connection.execute("DELETE FROM policy_versions")
                versions = {
                    c.document_id: (c.document_id, c.policy_id or c.document_id,
                                    c.effective_from.isoformat() if c.effective_from else None)
                    for c in chunks
                }
                connection.executemany("INSERT INTO policy_versions VALUES (?, ?, ?)", versions.values())
                connection.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    ((c.id, c.document_id, c.title, c.section, c.audience, c.body, key, cached[key])
                     for c, key in zip(chunks, keys, strict=True)),
                )
                connection.execute("INSERT INTO hr_fts SELECT id, title, section, body FROM chunks")
                connection.execute(
                    "INSERT INTO employee_fts SELECT id, title, section, body FROM chunks WHERE audience = 'employee'"
                )
                connection.execute("UPDATE revision SET value = value + 1, embedding_space = ?", (self.embedding_space,))
                connection.execute("PRAGMA user_version = 1")
        return len(pending)

    def search(
        self, question: str, embedding: Sequence[float], role: Role, mode: SearchMode,
        as_of: date | None = None, *, filter_effective: bool = True,
    ) -> list[Chunk]:
        query_vector = unit_vector(embedding)
        with closing(self._read()) as connection:
            connection.execute("BEGIN")
            space = connection.execute("SELECT embedding_space FROM revision").fetchone()[0]
            if space != self.embedding_space:
                raise sqlite3.OperationalError("The index must be built in the current model mode.")
            if connection.execute("PRAGMA user_version").fetchone()[0] == 0:
                # A pre-versioning index stays readable until the next successful import.
                rows = connection.execute(
                    "SELECT *, NULL AS policy_id, NULL AS effective_from "
                    "FROM chunks WHERE audience = 'employee' OR ? = 'hr'", (role,)
                ).fetchall()
            else:
                # Resolve the active version before applying visibility so an older
                # public revision cannot resurface after an HR-only revision takes effect.
                active = f"AND document_id IN ({ACTIVE_VERSIONS})" if filter_effective else ""
                rows = connection.execute(
                    f"""SELECT chunks.*, CASE WHEN effective_from IS NOT NULL THEN policy_id END AS policy_id,
                               effective_from
                        FROM chunks JOIN policy_versions USING (document_id)
                        WHERE (audience = 'employee' OR :role = 'hr') {active}""",
                    {"role": role, "as_of": (as_of or date.today()).isoformat()},
                ).fetchall()
            if not rows:
                return []
            vectors = np.stack([np.frombuffer(row["embedding"], dtype="<f4") for row in rows])
            scores = vectors @ query_vector
            ids = [row["id"] for row in rows]
            dense = sorted(range(len(rows)), key=lambda i: (-scores[i], ids[i]))[:CANDIDATES]
            ranks = [ids[i] for i in dense]
            keywords = _keyword_query(question) if mode == "hybrid" else ""
            if keywords:
                table = "hr_fts" if role == "hr" else "employee_fts"
                lexical = connection.execute(
                    f"SELECT id FROM {table} WHERE {table} MATCH ? "
                    f"AND id IN (SELECT value FROM json_each(?)) ORDER BY bm25({table}), id LIMIT ?",
                    (keywords, json.dumps(ids), CANDIDATES),
                )
                ranks = _fuse(ranks, [row["id"] for row in lexical])
            by_id = dict(zip(ids, rows, strict=True))
            result = []
            for chunk_id in ranks[:CONTEXT_SIZE]:
                row = by_id[chunk_id]
                effective = row["effective_from"]
                result.append(Chunk(
                    row["id"], row["document_id"], row["title"], row["section"], row["audience"], row["body"],
                    row["policy_id"], date.fromisoformat(effective) if effective else None,
                ))
            return result


def _fuse(*rankings: list[str]) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1 / (RRF_K + rank)
    return sorted(scores, key=lambda chunk_id: (-scores[chunk_id], chunk_id))
