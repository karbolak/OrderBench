from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class OrderItem:
    sku: str
    quantity: int
    unit: str


@dataclass(frozen=True)
class MatchedLine:
    item: OrderItem
    source_text: str


@dataclass(frozen=True)
class ReviewLine:
    source_text: str
    reason: str
    candidate_skus: tuple[str, ...] = ()


@dataclass(frozen=True)
class Draft:
    lines: tuple[MatchedLine | ReviewLine, ...]

    @property
    def status(self) -> Literal["ready_for_approval", "needs_review"]:
        if self.lines and all(isinstance(line, MatchedLine) for line in self.lines):
            return "ready_for_approval"
        return "needs_review"

    def as_json(self) -> dict:
        lines = []
        for line in self.lines:
            if isinstance(line, MatchedLine):
                lines.append({
                    "sku": line.item.sku,
                    "quantity": line.item.quantity,
                    "unit": line.item.unit,
                    "source_text": line.source_text,
                })
            else:
                lines.append({
                    "source_text": line.source_text,
                    "review_reason": line.reason,
                    "candidate_skus": list(line.candidate_skus),
                })
        return {"status": self.status, "lines": lines}


@dataclass(frozen=True)
class DraftResult:
    draft: Draft
    model_calls: int = 0
    estimated_api_spend_usd: float = 0.0
