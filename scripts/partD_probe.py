"""Check local Part D dependencies without changing existing model artifacts."""
import json
import time
import urllib.request


def main():
    started = time.perf_counter()
    request = urllib.request.Request(
        "http://localhost:11434/api/generate",
        data=json.dumps({"model": "qwen2.5:3b", "prompt": 'Return exactly {"category":"refund"}',
                         "stream": False, "options": {"temperature": 0, "seed": 42, "num_predict": 40}}).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    print(json.dumps({"model": result.get("model"), "response": result.get("response"),
                      "seconds": time.perf_counter() - started}), flush=True)
    from sentence_transformers import SentenceTransformer, CrossEncoder
    for cls, name in [(SentenceTransformer, "sentence-transformers/all-MiniLM-L6-v2"),
                      (CrossEncoder, "cross-encoder/ms-marco-MiniLM-L-6-v2")]:
        started = time.perf_counter()
        model = cls(name, device="cpu")
        output = model.encode(["policy test"], normalize_embeddings=True) if cls is SentenceTransformer else model.predict([("question", "policy")])
        print(name, output.shape, "seconds", time.perf_counter() - started, flush=True)


if __name__ == "__main__":
    main()
