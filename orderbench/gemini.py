"""Gemini text generation using the standard-library HTTP client."""

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .models import PROMPT


DEFAULT_MODEL = "gemini-3.1-flash-lite"
ENV_FILE = Path(__file__).resolve().parent.parent / ".env"


def project_key() -> str:
    try:
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return ""
    for line in lines:
        name, separator, value = line.partition("=")
        if separator and name.strip() == "GEMINI_API_KEY":
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                return value[1:-1].strip()
            return value
    return ""


class GeminiModel:
    def __init__(self, catalogue: Path, model: str = DEFAULT_MODEL,
                 input_rate: float = 0, output_rate: float = 0):
        if not re.fullmatch(r"[a-zA-Z0-9._-]+", model):
            raise ValueError("Provide a Gemini model ID without a path.")
        if any(rate < 0 or not math.isfinite(rate) for rate in (input_rate, output_rate)):
            raise ValueError("Rates must be finite and nonnegative.")
        self.model = model
        self.input_rate = input_rate
        self.output_rate = output_rate
        self.instructions = PROMPT + catalogue.read_text(encoding="utf-8")
        self.key = os.getenv("GEMINI_API_KEY", "").strip() or project_key()
        self.input_tokens = self.output_tokens = 0
        self.last_request = None
        self.interval = 0.0

    def authenticate(self):
        if not self.key:
            raise ValueError("Set GEMINI_API_KEY in your environment or project .env.")
        if not self.key.isascii() or not self.key.isprintable():
            raise ValueError("GEMINI_API_KEY contains invalid characters.")

    def _send(self, request: Request) -> dict:
        for attempt in range(3):
            self.last_request = time.monotonic()
            try:
                with urlopen(request, timeout=60) as response:
                    return json.load(response)
            except (TimeoutError, URLError) as error:
                if isinstance(error, URLError) and not isinstance(error.reason, TimeoutError):
                    raise
                if attempt == 2:
                    raise ValueError(
                        "Gemini timed out after 3 attempts. Rerun the same experiment "
                        "command to resume from the last saved email."
                    ) from None
                delay = max(5 * 2**attempt, self.last_request + self.interval - time.monotonic())
                print(f"Gemini timed out. Retrying in {delay:.1f}s (retry {attempt + 1}/2).",
                      file=sys.stderr)
                time.sleep(delay)

    def __call__(self, lines: dict[str, str]) -> tuple[dict, float]:
        self.authenticate()
        payload = {
            "systemInstruction": {"parts": [{"text": self.instructions}]},
            "contents": [{"role": "user", "parts": [{"text": json.dumps(lines)}]}],
            "generationConfig": {"responseMimeType": "application/json"},
        }
        request = Request(
            f"https://generativelanguage.googleapis.com/v1beta/models/{self.model}:generateContent",
            data=json.dumps(payload).encode(),
            headers={"x-goog-api-key": self.key, "Content-Type": "application/json"},
        )
        try:
            result = self._send(request)
        except HTTPError as error:
            hints = {
                400: "Check the API key and model configuration.",
                403: "Check project access and key restrictions in Google AI Studio.",
                404: "Check model availability for this project.",
                429: "Quota reached. Check the project's rate limits in Google AI Studio.",
            }
            hint = hints.get(error.code, "Check the service and try again.")
            raise ValueError(f"Gemini HTTP {error.code}. {hint}") from None

        usage = result["usageMetadata"]
        self.input_tokens = usage["promptTokenCount"]
        self.output_tokens = usage["totalTokenCount"] - self.input_tokens
        if self.input_tokens < 0 or self.output_tokens < 0:
            raise ValueError("Invalid Gemini token usage.")
        spend = (self.input_tokens * self.input_rate + self.output_tokens * self.output_rate) / 1e6
        candidates = result.get("candidates")
        if not candidates or candidates[0].get("finishReason") != "STOP":
            return {}, spend
        parts = candidates[0].get("content", {}).get("parts", [])
        content = "".join(part.get("text", "") for part in parts if not part.get("thought"))
        try:
            return json.loads(content), spend
        except ValueError:
            return {}, spend
