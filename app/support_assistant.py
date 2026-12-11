"""Public Part E interface: answer(question) -> JSON-serializable result."""
import json
from app.local_model import generate
from app.partd_common import REFUSAL, prompt, read_json
from app.retrieval import get_retriever
from guardrails.input_guard import check_input, harmful_content
from guardrails.output_guard import sanitize_output


def answer(question):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a nonempty string")
    policy = harmful_content(question)
    if policy["action"] != "allow":
        return {"answer": policy["message"], "refused": policy["action"] == "block", "sources": [],
                "guardrails": {"harmful_content": policy["action"], "threshold": "not_run"}}
    guards = check_input(question)
    if guards["blocked"]:
        return {"answer": REFUSAL, "refused": True, "sources": [],
                "guardrails": {"input": guards, "threshold": "not_run"}}
    config = read_json("models/partD_config.json")
    retriever = get_retriever()
    rankings = retriever.rankings(question)
    similarity = rankings["dense"][0][1]
    guardrails = {"input": guards, "harmful_content": "allow", "dense_similarity": similarity,
                  "threshold_value": config["threshold"], "threshold": "pass"}
    if similarity < config["threshold"]:
        guardrails["threshold"] = "refuse"
        return {"answer": REFUSAL, "refused": True, "sources": [], "guardrails": guardrails}
    ids = [doc for doc, _ in rankings[config["retriever"]][:3]]
    context = "\n".join(retriever.by_id[doc] for doc in ids)
    policy_texts = {doc: retriever.by_id[doc].split(": ", 1)[1] for doc in ids}
    schema = {"type": "object", "properties": {
        "answer": {"type": "string", "enum": [REFUSAL] + list(policy_texts.values())},
        "sources": {"type": "array", "items": {"type": "string", "enum": ids}, "maxItems": 1}},
        "required": ["answer", "sources"], "additionalProperties": False}
    augmented = prompt("rag_answer.txt").replace("{context}", context).replace("{question}", json.dumps(question))
    raw = generate(augmented, max_tokens=300, response_schema=schema)
    try:
        result = json.loads(raw)
        assert isinstance(result["answer"], str) and isinstance(result["sources"], list)
        assert all(isinstance(doc, str) and doc in ids for doc in result["sources"])
        if result["answer"] == REFUSAL:
            assert result["sources"] == []
        else:
            assert len(result["sources"]) == 1
            assert result["answer"] == policy_texts[result["sources"][0]], "Answer must quote its source exactly"
        response = sanitize_output(result["answer"])
        sources = list(dict.fromkeys(result["sources"])) if response != REFUSAL else []
        guardrails["generation_invalid"] = False
        guardrails["grounding"] = "exact_policy_quote" if response != REFUSAL else "refusal"
    except (ValueError, KeyError, TypeError, AssertionError):
        response, sources = REFUSAL, []
        guardrails["generation_invalid"] = True
        guardrails["grounding"] = "invalid_output_refused"
    return {"answer": response, "refused": response == REFUSAL, "sources": sources,
            "guardrails": guardrails, "retrieved_sources": ids}
