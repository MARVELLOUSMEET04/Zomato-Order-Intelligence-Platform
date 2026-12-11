"""Shared paths and JSON I/O for the local support assistant."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFUSAL = "I don't have information about that. Please contact support."
LABELS = ["delivery_delay", "refund", "wrong_item", "payment_failure", "food_quality", "account"]


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def write_json(path, value):
    target = ROOT / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def prompt(name):
    return (ROOT / "prompts" / name).read_text(encoding="utf-8")
