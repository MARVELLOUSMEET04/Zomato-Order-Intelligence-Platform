"""Local deterministic Ollama inference, with an auditable response cache.

No remote endpoints, credentials, paid API, or silent model fallback are used.
"""
import hashlib
import json
import os
import urllib.request

from app.partd_common import ROOT, read_json, write_json

MODEL = "qwen2.5:3b"
CACHE_PATH = "reports/partD_model_calls.json"


def generate(text, *, json_output=True, max_tokens=700, response_schema=None):
    payload = {"model": MODEL, "prompt": text, "stream": False,
               "options": {"temperature": 0, "seed": 42, "num_predict": max_tokens,
                           "num_ctx": 4096}}
    if json_output:
        payload["format"] = response_schema if response_schema is not None else "json"
    key = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    # Persist prompts only in explicitly enabled synthetic evaluation runs, never by
    # default in future Part E calls that could contain customer personal data.
    use_cache = os.environ.get("PARTD_EVAL_CACHE") == "1"
    cache = read_json(CACHE_PATH) if use_cache and (ROOT / CACHE_PATH).exists() else {}
    if key in cache:
        return cache[key]["response"]
    request = urllib.request.Request("http://localhost:11434/api/generate",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=180) as response:
        result = json.load(response)
    if not result.get("done"):
        raise RuntimeError("Local model did not finish")
    raw = result["response"]
    if use_cache:
        cache[key] = {"request": payload, "response": raw, "model": result["model"],
                      "done_reason": result.get("done_reason"), "eval_count": result.get("eval_count")}
        write_json(CACHE_PATH, cache)
    return raw
