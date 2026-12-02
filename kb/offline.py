from kb.corpus import Chunk
from kb.models import Claim, DeepSeekModels, Draft

FIRST_DAY = "What should I complete before my first day?"
RELOCATION = "What is the approval threshold for a relocation exception?"
NO_POLICY = "Does Meridian offer pet insurance?"
SCENARIOS = {
    FIRST_DAY.casefold(): ("new-hire-checklist", "Before your first day"),
    RELOCATION.casefold(): ("relocation-exceptions", "Approval threshold"),
}


class OfflineModels(DeepSeekModels):
    """A deterministic local adapter for smoke tests and the guided demo."""

    def answer(self, question: str, sources: list[Chunk]) -> Draft | None:
        target = SCENARIOS.get(question.strip().casefold())
        for source in sources:
            if (source.document_id, source.section) == target:
                return Draft(status="answered", claims=[Claim(text=source.body, source_ids=[source.id])])
        return None
