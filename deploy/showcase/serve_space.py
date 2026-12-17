"""Run Zomato Order Intelligence and its Gradio guide on the hosted Space."""

import os
from pathlib import Path
import sys
from zipfile import ZipFile

HOME = Path(__file__).resolve().parent
SOURCE = HOME / "dispatch_runtime"
os.environ.pop("PARTD_EVAL_CACHE", None)
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
with ZipFile(HOME / "dispatch_source.zip") as archive:
    archive.extractall(SOURCE)
sys.path.insert(0, str(SOURCE))

from functools import lru_cache

from app import main as api
from app.partd_common import REFUSAL, read_json
from app.retrieval import build_index, client, COLLECTION, get_retriever
from guardrails.input_guard import harmful_content, keyword_check
from guardrails.output_guard import sanitize_output
from showcase import make_app


@lru_cache(maxsize=1)
def policy_retriever():
    if COLLECTION not in {item.name for item in client().list_collections()}:
        (SOURCE / "reports").mkdir(exist_ok=True)
        build_index()
    return get_retriever()


def hosted_answer(question):
    """Quote a matched policy without sending questions to a generation service."""
    policy = harmful_content(question)
    if policy["action"] != "allow":
        return {"answer": policy["message"], "refused": policy["action"] == "block",
                "sources": [], "guardrails": {"harmful_content": policy["action"],
                                               "threshold": "not_run"}}
    blocked = keyword_check(question)
    checks = {"input": {"blocked": blocked}, "threshold": "not_run"}
    if blocked:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": checks}

    retriever = policy_retriever()
    config = read_json("models/partD_config.json")
    ranking = retriever.rankings(question)
    similarity = ranking["dense"][0][1]
    threshold = config["threshold"]
    ranked_policies = ranking[config["retriever"]]
    passed = similarity >= threshold and bool(ranked_policies)
    checks.update(dense_similarity=similarity, threshold_value=threshold,
                  threshold="pass" if passed else "refuse")
    if not passed:
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": checks}
    source = ranked_policies[0][0]
    checks["grounding"] = "exact_policy_quote"
    return {"answer": sanitize_output(retriever.by_id[source].split(": ", 1)[1]),
            "refused": False, "sources": [source], "guardrails": checks}


api.support_answer = hosted_answer
app = make_app()


def run():
    import gradio as gr
    import spaces
    import uvicorn
    from app.retrieval import EMBEDDING_MODEL, EMBEDDING_REVISION, model_source
    from sentence_transformers import SentenceTransformer

    @spaces.GPU(duration=60)
    def gpu_policy(question):
        question = question.strip()
        if not question or len(question) > 500 or keyword_check(question):
            return REFUSAL
        safety = harmful_content(question)
        if safety["action"] != "allow":
            return safety["message"]
        records = read_json("data/help_center.json")
        source, revision = model_source(EMBEDDING_MODEL, EMBEDDING_REVISION)
        model = SentenceTransformer(source, revision=revision, device="cuda")
        vectors = model.encode([question] + [r["text"] for r in records],
                               convert_to_tensor=True, normalize_embeddings=True)
        score, index = (vectors[1:] @ vectors[0]).max(dim=0)
        if score.item() < read_json("models/partD_config.json")["threshold"]:
            return REFUSAL
        record = records[index.item()]
        return sanitize_output(record["text"]) + " [" + record["doc_id"] + "]"

    with gr.Blocks(title="Zomato Order Intelligence guide", analytics_enabled=False) as guide:
        gr.Markdown(
            "# Zomato Order Intelligence\n"
            "[Open the operations workspace](/journey/dispatch/) to compare models on synthetic orders.\n\n"
            "[Open Policy Desk](/journey/dispatch/support/) to retrieve citations from the demo policy library."
        )
        question = gr.Textbox(label="GPU policy lookup", max_lines=3)
        answer = gr.Textbox(label="Cited policy answer", interactive=False)
        gr.Button("Search policy library").click(gpu_policy, question, answer)

    mounted = gr.mount_gradio_app(app, guide, path="/guide", ssr_mode=False)
    port = int(os.environ.get("GRADIO_SERVER_PORT") or os.environ.get("PORT") or 7860)
    uvicorn.run(mounted, host="0.0.0.0", port=port, access_log=False)


if __name__ == "__main__":
    run()
