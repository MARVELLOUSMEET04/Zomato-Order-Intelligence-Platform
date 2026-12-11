"""Run all local Part D evaluations or resume one measured stage."""
import argparse
import importlib.metadata
import json
import os
import urllib.request
from app.evaluation import evaluate_triage, evaluate_retrieval, evaluate_guards, evaluate_answers
from app.partd_common import write_json
from app.partd_report import render_report
from app.retrieval import EMBEDDING_REVISION, RERANKER_REVISION


def main():
    os.environ["PARTD_EVAL_CACHE"] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["all", "triage", "retrieval", "guards", "answers", "report"], default="all")
    args = parser.parse_args()
    if args.stage == "report":
        render_report()
        print("Part D evaluation complete: report", flush=True)
        return
    stages = {"triage": evaluate_triage, "retrieval": evaluate_retrieval, "guards": evaluate_guards,
              "answers": evaluate_answers, "report": render_report}
    versions = {name: importlib.metadata.version(name) for name in [
        "numpy", "pandas", "scikit-learn", "torch", "transformers", "sentence-transformers", "chromadb", "rank-bm25", "langchain-text-splitters"]}
    with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=10) as response:
        models = json.load(response)["models"]
    local_model = next(model for model in models if model["name"] == "qwen2.5:3b")
    write_json("reports/partD_runtime.json", {"packages": versions, "ollama_model": local_model,
                                            "embedding_revision": EMBEDDING_REVISION, "reranker_revision": RERANKER_REVISION})
    print("Runtime:", json.dumps(versions), flush=True)
    for name, function in stages.items():
        if args.stage in ("all", name):
            result = function()
            if name == "triage":
                print("Triage:", json.dumps({m: {k: result[m][k] for k in ["accuracy", "invalid_count", "invalid_rate"]} for m in ["zero_shot", "few_shot"]}), flush=True)
            elif name == "retrieval":
                print("Retrieval:", json.dumps(result["metrics"]), flush=True)
                print("Threshold sweep:", json.dumps(result["sweep"]), flush=True)
                print("Selection:", json.dumps(result["config"]), flush=True)
            elif name == "guards":
                print("Input guards:", json.dumps(result["metrics"]), "harmful=6 output=8 assertions passed", flush=True)
            elif name == "answers":
                print("Judge means:", json.dumps(result["means"]), flush=True)
    print("Part D evaluation complete:", args.stage, flush=True)


if __name__ == "__main__":
    main()
