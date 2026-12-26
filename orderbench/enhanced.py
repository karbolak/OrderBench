"""Conservative syntax normalization before exact catalogue matching."""

import re
from dataclasses import replace

from .baseline import Baseline, normalize
from .drafts import MatchedLine, ReviewLine


NUMBERS = {
    word: str(number) for number, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
PREFIX = re.compile(r"^(?:(?:please |could you |can you )?(?:send|ship|supply|add)|we need|i need) ")
TRAILING_QUANTITY = re.compile(r"(.+?)\s*(?::| — | - )\s*([a-z]+|[0-9]+)\s+([a-z]+)")


class EnhancedBaseline(Baseline):
    def parse_line(self, source_text: str) -> MatchedLine | ReviewLine:
        text = normalize(source_text).rstrip(".?!")
        text = re.sub(r"^[-*] ", "", text)
        text = PREFIX.sub("", text).removesuffix(" please")
        trailing = TRAILING_QUANTITY.fullmatch(text)
        if trailing:
            product, quantity, unit = trailing.groups()
            text = f"{quantity} {unit} {product}"

        quantity, _, remainder = text.partition(" ")
        remainder = re.sub(r"^pcs? ", "each ", remainder)
        parsed = super().parse_line(f"{NUMBERS.get(quantity, quantity)} {remainder}")
        return replace(parsed, source_text=source_text)
