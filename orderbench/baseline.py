import csv
import re
from dataclasses import dataclass
from pathlib import Path

from .drafts import Draft, DraftResult, MatchedLine, OrderItem, ReviewLine


UNITS = {
    "ea": "each", "each": "each", "piece": "each", "pieces": "each",
    "box": "box", "boxes": "box", "pack": "pack", "packs": "pack",
    "roll": "roll", "rolls": "roll", "case": "case", "cases": "case",
    "pallet": "pallet", "pallets": "pallet",
}
HEADER = re.compile(r"(?:from|to|date|subject):", re.IGNORECASE)
REQUEST = re.compile(r"(?:[-*]\s+)?([+-]?\d+(?:\.\d+)?)\s+(.+)", re.ASCII)
BOILERPLATE = {"hello", "hi", "please send", "thanks", "thank you"}
HISTORY_SUFFIX = " like last time"


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


@dataclass(frozen=True)
class Product:
    sku: str
    unit: str


def request_lines(email: str) -> list[str]:
    lines = []
    reading_headers = True
    for source_text in email.splitlines():
        if reading_headers and HEADER.match(source_text):
            continue
        reading_headers = False
        if not source_text.strip() or normalize(source_text).rstrip(".,!:") in BOILERPLATE:
            continue
        lines.append(source_text)
    return lines


class Baseline:
    def __init__(self, catalogue_path: Path):
        self.products_by_term: dict[str, set[Product]] = {}
        self.products_by_sku: dict[str, Product] = {}
        with catalogue_path.open(encoding="utf-8", newline="") as catalogue:
            for row in csv.DictReader(catalogue):
                sku = row["sku"].strip()
                sku_key = normalize(sku)
                unit = normalize(row["unit"])
                if not sku_key or sku_key in self.products_by_sku or UNITS.get(unit) != unit:
                    raise ValueError(f"Invalid catalogue SKU or unit: {sku!r}, {unit!r}")
                product = Product(sku, unit)
                self.products_by_sku[sku_key] = product
                for term in (sku, row["name"], *row["aliases"].split("|")):
                    if key := normalize(term):
                        self.products_by_term.setdefault(key, set()).add(product)
        if not self.products_by_sku:
            raise ValueError("Catalogue contains no products")

    def __call__(self, email: str) -> DraftResult:
        lines = [self.parse_line(source) for source in request_lines(email)]
        if not lines:
            lines.append(ReviewLine("", "No order lines found in the email body."))
        return DraftResult(Draft(tuple(lines)))

    def parse_line(self, source_text: str) -> MatchedLine | ReviewLine:
        match = REQUEST.fullmatch(source_text.strip())
        if not match:
            return ReviewLine(source_text, "Expected a line beginning with a numeric quantity.")

        quantity_text, description = match.groups()
        description = normalize(description).rstrip(".")
        first_word, _, remainder = description.partition(" ")
        unit = UNITS.get(first_word)
        if unit is not None:
            description = remainder.removeprefix("of ")

        refers_to_history = description.endswith(HISTORY_SUFFIX)
        term = description.removesuffix(HISTORY_SUFFIX)
        exact = self.products_by_sku.get(term)
        candidates = {exact} if exact else self.products_by_term.get(term, set())
        skus = tuple(sorted(product.sku for product in candidates))

        if not candidates:
            return ReviewLine(source_text, "No catalogue SKU or alias matched the product description.")
        if len(candidates) > 1:
            return ReviewLine(source_text, "Several catalogue products match. Specify an exact SKU or product variant.", skus)
        if refers_to_history:
            return ReviewLine(source_text, "The request depends on prior order history, which is unavailable.", skus)
        try:
            quantity = int(quantity_text)
        except ValueError:
            quantity = 0
        if quantity <= 0:
            return ReviewLine(source_text, "Quantity must be a positive whole number.", skus)

        product = next(iter(candidates))
        if unit is None:
            return ReviewLine(source_text, f"Specify a unit. The catalogue sells this SKU by {product.unit}.", skus)
        if unit != product.unit:
            reason = f"Requested unit '{unit}' differs from catalogue unit '{product.unit}'."
            return ReviewLine(source_text, reason, skus)
        return MatchedLine(OrderItem(product.sku, quantity, unit), source_text)
