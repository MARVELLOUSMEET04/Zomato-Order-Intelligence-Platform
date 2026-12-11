"""Prompt-based ticket routing; invalid model outputs remain errors."""
import json
from app.local_model import generate
from app.partd_common import LABELS


def classify_ticket(text, prompt):
    raw = generate(prompt.replace("{ticket}", json.dumps(text)), max_tokens=80)
    try:
        parsed = json.loads(raw)
        valid = isinstance(parsed, dict) and set(parsed) == {"category"} and parsed["category"] in LABELS
    except (ValueError, TypeError):
        valid = False
        parsed = {}
    return {"category": parsed["category"] if valid else None, "invalid": not valid, "raw": raw}
