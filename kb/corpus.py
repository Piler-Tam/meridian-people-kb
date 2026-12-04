import re
import tomllib
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from kb.config import Role

HEADING = re.compile(r"^## ([^\n]+)$", re.MULTILINE)
DOCUMENT_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
WORD = re.compile(r"\S+")
CHUNK_WORDS = 350
OVERLAP_WORDS = 50


@dataclass(frozen=True)
class Chunk:
    id: str
    document_id: str
    title: str
    section: str
    audience: Role
    body: str
    policy_id: str | None = None
    effective_from: date | None = None

    @property
    def embedding_text(self) -> str:
        return f"{self.title}\n{self.section}\n{self.body}"


def _excerpts(text: str) -> Iterator[str]:
    words = list(WORD.finditer(text))
    start = 0
    while start < len(words):
        end = min(start + CHUNK_WORDS, len(words))
        yield text[words[start].start() : words[end - 1].end()]
        if end == len(words):
            return
        start = end - OVERLAP_WORDS


def read_document(path: Path) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    header, delimiter, body = raw.removeprefix("+++\n").partition("\n+++\n")
    if not raw.startswith("+++\n") or not delimiter:
        raise ValueError(f"{path.name}: expected TOML front matter between +++ lines")
    metadata = tomllib.loads(header)
    document_id = metadata.get("id")
    title = metadata.get("title")
    audience = metadata.get("audience")
    policy_id = metadata.get("policy_id")
    effective_from = metadata.get("effective_from")
    if not isinstance(document_id, str) or not DOCUMENT_ID.fullmatch(document_id):
        raise ValueError(f"{path.name}: invalid document id")
    if not isinstance(title, str) or not title.strip() or "\n" in title:
        raise ValueError(f"{path.name}: expected a one-line title")
    if audience not in ("employee", "hr"):
        raise ValueError(f"{path.name}: audience must be employee or hr")
    if policy_id is not None or effective_from is not None:
        if not isinstance(policy_id, str) or not DOCUMENT_ID.fullmatch(policy_id) or type(effective_from) is not date:
            raise ValueError(f"{path.name}: versions require a policy_id and a TOML date for effective_from")

    headings = list(HEADING.finditer(body))
    if not headings or body[: headings[0].start()].strip():
        raise ValueError(f"{path.name}: the document must begin with a level-two heading")
    chunks = []
    seen = set()
    for position, heading in enumerate(headings):
        section = heading[1].strip()
        end = headings[position + 1].start() if position + 1 < len(headings) else len(body)
        excerpts = list(_excerpts(body[heading.end() : end]))
        if not section or section in seen or not excerpts:
            raise ValueError(f"{path.name}: section headings must be unique and have content")
        seen.add(section)
        chunks.extend(
            Chunk(
                f"{document_id}:{position + 1}:{part}", document_id, title, section,
                audience, excerpt, policy_id, effective_from,
            )
            for part, excerpt in enumerate(excerpts, start=1)
        )
    return chunks


def read_corpus(directory: Path) -> list[Chunk]:
    if not directory.is_dir():
        raise ValueError(f"Corpus directory does not exist: {directory}")
    chunks = []
    seen = set()
    versions = set()
    for path in sorted(directory.glob("*.md")):
        document = read_document(path)
        first = document[0]
        document_id = first.document_id
        if document_id in seen:
            raise ValueError(f"{path.name}: duplicate document id {document_id}")
        seen.add(document_id)
        version = (first.policy_id or document_id, first.effective_from)
        if version in versions:
            raise ValueError(f"{path.name}: duplicate effective date for policy {version[0]}")
        versions.add(version)
        chunks.extend(document)
    return chunks
