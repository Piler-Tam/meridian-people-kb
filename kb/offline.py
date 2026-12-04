from kb.corpus import Chunk
from kb.models import Claim, DeepSeekModels, Draft

FIRST_DAY = "What should I complete before my first day?"
RELOCATION = "What is the approval threshold for a relocation exception?"
CARRYOVER = "How many unused leave days can I carry over, and when do they expire?"
NO_POLICY = "Does Meridian offer pet insurance?"
SCENARIOS = {
    FIRST_DAY.casefold(): ("new-hire-checklist", "Before your first day"),
    RELOCATION.casefold(): ("relocation-exceptions", "Approval threshold"),
    CARRYOVER.casefold(): ("annual-leave", "Carryover (HR-014)"),
}


class OfflineModels(DeepSeekModels):
    """A deterministic local adapter for smoke tests and the guided demo."""

    def answer(self, question: str, sources: list[Chunk]) -> Draft | None:
        target = SCENARIOS.get(question.strip().casefold())
        for source in sources:
            if (source.policy_id or source.document_id, source.section) == target:
                return Draft(status="answered", claims=[Claim(text=source.body, source_ids=[source.id])])
        return None
