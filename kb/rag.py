from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from kb.config import Role, SearchMode, Settings
from kb.corpus import Chunk
from kb.index import Index
from kb.models import Claim, DeepSeekModels, Draft, Models
from kb.offline import OfflineModels

INSUFFICIENT = "I couldn't find enough information in the knowledge base to answer that question."
UNAVAILABLE = "The knowledge base is temporarily unavailable. Please try again."


class Citation(BaseModel):
    id: str
    document_id: str
    title: str
    section: str
    excerpt: str


class Answer(BaseModel):
    status: Literal["answered", "insufficient"]
    message: str | None = None
    claims: list[Claim]
    citations: list[Citation]


@dataclass(frozen=True)
class Outcome:
    answer: Answer
    retrieved: list[Chunk]


def verified_answer(draft: Draft | None, retrieved: list[Chunk]) -> Answer:
    insufficient = Answer(status="insufficient", message=INSUFFICIENT, claims=[], citations=[])
    if draft is None or draft.status != "answered" or not draft.claims:
        return insufficient

    sources = {chunk.id: chunk for chunk in retrieved}
    citations = {}
    claims = []
    for claim in draft.claims:
        if not claim.text.strip() or not claim.source_ids or any(key not in sources for key in claim.source_ids):
            return insufficient
        source_ids = list(dict.fromkeys(claim.source_ids))
        claims.append(Claim(text=claim.text.strip(), source_ids=source_ids))
        for key in source_ids:
            chunk = sources[key]
            citations[key] = Citation(
                id=key, document_id=chunk.document_id, title=chunk.title,
                section=chunk.section, excerpt=chunk.body,
            )
    return Answer(status="answered", claims=claims, citations=list(citations.values()))


class Rag:
    def __init__(self, index: Index, models: Models):
        self.index = index
        self.models = models

    def retrieve(self, question: str, role: Role, mode: SearchMode) -> list[Chunk]:
        embedding, = self.models.embed([question], query=True)
        return self.index.search(question, embedding, role, mode)

    def ask(self, question: str, role: Role, mode: SearchMode) -> Outcome:
        retrieved = self.retrieve(question, role, mode)
        draft = self.models.answer(question, retrieved) if retrieved else None
        return Outcome(verified_answer(draft, retrieved), retrieved)


def build_rag(settings: Settings) -> Rag:
    return Rag(Index(settings.db_path), OfflineModels() if settings.offline else DeepSeekModels())
