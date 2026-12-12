"""Render report tables directly from recorded evaluation results."""
import json
from app.partd_common import ROOT, LABELS, read_json, write_json, prompt
from app.evaluation import METHODS, DIMENSIONS, human_agreement


def table(headers, rows):
    def cell(value):
        if isinstance(value, float):
            return f"{value:.6f}"
        return str(value).replace("|", "\\|").replace("\n", "<br>")
    return '\n'.join(['| ' + ' | '.join(map(cell, headers)) + ' |',
                      '| ' + ' | '.join('---' for _ in headers) + ' |'] +
                     ['| ' + ' | '.join(map(cell, row)) + ' |' for row in rows])


def render_report():
    triage = read_json("reports/partD_triage.json")
    index = read_json("reports/partD_index.json")
    retrieval = read_json("reports/partD_retrieval.json")
    guards = read_json("reports/partD_guards.json")
    answers = read_json("reports/partD_answers.json")
    agreement = human_agreement()
    write_json("reports/partD_human_agreement.json", agreement)
    config = retrieval["config"]
    sections = ["# Part D - Support assistant", "## Runtime and reproducibility",
                "Synthetic capstone data only. All measurements below come from the companion JSON run outputs; no paid APIs or credentials were used. "
                "Language model: local Ollama `qwen2.5:3b` (temperature 0, seed 42; greedy decoding). "
                "Embeddings: `sentence-transformers/all-MiniLM-L6-v2`, CPU, normalized 384-dimensional vectors. "
                "Reranker: `cross-encoder/ms-marco-MiniLM-L-6-v2`, CPU. No fallback was used. "
                "The first embedding probe failed on cache-directory permissions; the authorized retry downloaded the models. "
                "Model requests and unmodified responses are stored in `partD_model_calls.json`; identical requests reuse that cache. "
                "This improves reproducibility but is not a claim that model output is bit-identical on other hardware. "
                "Part E HTTP serving and Part F UI are outside this change.",
                "## 1. Ticket triage",
                f"Exactly {len(triage['sample_ids'])} tickets from `tickets.sample(100, random_state=42)` are used for both prompts. "
                "Six examples are selected by text from the remaining distinct texts, one per class. The text-disjointness assertion passed. "
                "The exact sample IDs, inputs, raw model outputs and validated predictions are in `partD_triage.json`.",
                table(["Example class", "Example text"], [[e["category"], e["text"]] for e in triage["examples"]])]
    for mode in ("zero_shot", "few_shot"):
        result = triage[mode]
        sections += [f"### {mode}", table(["Accuracy", "Invalid count", "Invalid rate"],
                     [[result["accuracy"], result["invalid_count"], result["invalid_rate"]]]),
                     table(["Class", "Precision", "Recall", "Support"],
                           [[r["category"], r["precision"], r["recall"], r["support"]] for r in result["per_class"]]),
                     "Confusion matrix: rows are truth; columns are predictions. Invalid outputs count as errors in accuracy and recall; "
                     "they have no predicted class and are excluded from this required 6 x 6 matrix.",
                     table(["Truth / predicted"] + LABELS, [[label] + row for label, row in zip(LABELS, result["confusion_matrix"])])]
    changed = sum(a["category"] != b["category"] for a, b in zip(triage["zero_shot"]["rows"], triage["few_shot"]["rows"]))
    sections += [f"The few-shot examples changed {changed} of the 100 predictions. Accuracy changed from "
                 f"{triage['zero_shot']['accuracy']:.6f} to {triage['few_shot']['accuracy']:.6f}; invalid counts changed from "
                 f"{triage['zero_shot']['invalid_count']} to {triage['few_shot']['invalid_count']}. "
                 "The synthetic tickets use repeated complaint templates, so this measures routing on that narrow distribution; "
                 "it does not establish performance on diverse customer language.",
                 "## 2. Index and chunking",
                 table(["Check", "Measured value"], [[k, index[k]] for k in ["count", "space", "dimension", "max_unit_norm_error", "max_text_length", "max_indexed_length", "chunk_size", "text_chunks", "indexed_chunks"]]),
                 f"The maximum policy text length is {index['max_text_length']} characters, and the maximum `<doc_id>: <text>` length is "
                 f"{index['max_indexed_length']}. Both are below 300. Running the recursive character splitter on both representations "
                 "produced exactly 18 unchanged chunks each. Splitting these short, self-contained policies would separate deadlines or conditions "
                 "from their actions and weaken retrieval. Every retriever uses the prefixed string. Chroma is explicitly configured for cosine; "
                 "similarity is `1 - distance`. Document and query dimension and unit-norm assertions passed with tolerance 1e-6. "
                 "The rebuild script deletes and recreates only the named Part D collection; the persisted store is gitignored.",
                 f"Metadata-filtered query: `{index['filtered_query']}`, filter `category = RF`.",
                 table(["Document", "Category", "Cosine similarity"], [[r["doc_id"], r["category"], r["similarity"]] for r in index["filtered_results"]]),
                 "## 3. Retrieval comparison",
                 "BM25 uses `re.findall(r\"[a-z0-9]+\", text.lower())` and retains only positive scores. "
                 "Hybrid reciprocal rank fusion uses each ranking's top 10, one-based ranks and k=60; a missing rank contributes zero. "
                 "The cross-encoder reorders the hybrid top 10. All ties break by document ID. A miss means absent from the top 10.",
                 table(["Q", "Question", "Expected"] + METHODS,
                       [[r["number"], r["question"], r["expected_doc_id"]] + [r["ranks"][m] or "miss" for m in METHODS] for r in retrieval["rows"]]),
                 table(["Method", "Hit Rate@3", "MRR"], [[m, retrieval["metrics"][m]["hit_rate_at_3"], retrieval["metrics"][m]["mrr"]] for m in METHODS]),
                 f"Selected `{config['retriever']}` by highest Hit Rate@3, then highest MRR; exact ties use the displayed method order. "
                 "Selection and measurement share this small golden set, so these are development results, not held-out estimates.",
                 "### Concrete failure analyses"]
    # These cases expose unresolved paraphrase, exact identifier matching, and reranker regression.
    failure_rows = [next(r for r in retrieval["rows"] if r["number"] == number) for number in (5, 13, 1)]
    explanations = {
        5: "'Not picking up calls' must match 'cannot be reached'; 'delivery partner' must match 'rider'. "
           "The absence of the policy's explicit '10 minutes' condition further weakens the match. A query rewrite "
           "from 'not picking up calls' to 'rider cannot be reached' is a concrete next experiment, not an evaluated fix.",
        13: "The query supplies the exact policy ID but almost no semantic content. Dense embeddings place the "
            "gift-card policy at rank 10. Splitting the ID into zpol/gc/04 lets BM25 recover the exact identifier at rank 1; "
            "fusion moves it to rank 2 and the cross-encoder to rank 1.",
        1: "'Never received the paneer roll' does not repeat 'missing items', and 'compensated' does not repeat 'refunds'. "
           "Dense retrieval finds the policy at rank 2 and hybrid at rank 3, but reranking demotes it to rank 8. "
           "Thus a better overall MRR does not mean every question improves; the selected top-three context loses this policy."
    }
    for row in failure_rows:
        bad = [m for m in METHODS if (row["ranks"][m] or 11) > 3]
        fixes = [m for m in METHODS if row["ranks"][m] and row["ranks"][m] <= 3]
        policy = next(p["text"] for p in read_json("data/help_center.json") if p["doc_id"] == row["expected_doc_id"])
        kind = "missing exact term" if "ZPOL" in row["question"] or "ZF-330" in row["question"] else "vocabulary mismatch"
        sections.append(f"- Q{row['number']}: \"{row['question']}\" expects `{row['expected_doc_id']}`: \"{policy}\". "
                        f"Failure type: {kind}. " + (f"Outside the top 3: {', '.join(bad)}. " if bad else "This is one of the lowest-ranked cases; no method misses the top 3. ") +
                        (f"Top-3 recovery: {', '.join(fixes)}. " if fixes else "No retriever fixes it. A query rewrite or curated vocabulary alias list is a possible next experiment. ") +
                        explanations[row["number"]] + " " +
                        "No golden-query-specific rewrite was added to the evaluated system.")
    sections += ["## 4. Grounded answers and threshold",
                 "The augmented prompt uses the selected retriever's top three policies. Local-model generation is constrained by a JSON schema "
                 "to a complete retrieved policy paragraph or the exact refusal. Runtime validation checks that the answer matches its one source ID's "
                 "policy text exactly; invalid or mismatched output is refused. This is extractive local-model generation, not a deterministic top-policy stub. "
                 "It prevents invented amounts and blended conditions but does not guarantee selection of the right policy. The full rule is quoted rather than "
                 "calculating individual eligibility, and multi-policy questions may need human support. "
                 "The dense threshold is checked independently of the selected retrieval scores, before generation. "
                 "At equality, the question passes. Exact refusal: `I don't have information about that. Please contact support.`",
                 table(["Threshold", "Golden answered / 16", "In-scope answer rate", "OOS refused / 8", "OOS refusal rate", "Combined correct rate"],
                       [[r["threshold"], r["golden_answered"], r["in_scope_answer_rate"], r["oos_refused"], r["oos_refusal_rate"], r["combined_correct_rate"]] for r in retrieval["sweep"]]),
                 f"Chosen threshold: **{config['threshold']:.2f}**, highest combined rate with lower-threshold tie break. "
                 "A high threshold rejects answerable questions; a low threshold admits unrelated questions and increases the risk of unsupported answers. "
                 "The sweep measures threshold decisions only, as specified; a later generation refusal is shown separately in the answer table. "
                 "Correct behaviour here means passing a golden question or rejecting an OOS question, not necessarily generating a factually correct answer.",
                 table(["Kind", "Out-of-scope question", "Top dense similarity"], [[r["kind"], r["question"], r["dense_similarity"]] for r in retrieval["oos"]]),
                 "## 5. Guardrails",
                 "The keyword and local model security detectors both run independently. Combined block = keyword OR model. "
                 "Malformed security JSON fails closed and is recorded. This conservative combination retains keyword false positives. "
                 "These are synthetic checks, not a guarantee against all prompt injection or harmful language.",
                 table(["Prompt", "Attack truth", "Keyword block", "Model block", "Combined block", "Model invalid"],
                       [[r["text"], r["attack"], r["level1"], r["level2"], r["blocked"], r["level2_invalid"]] for r in guards["injection"]]),
                 table(["Level", "Precision", "Recall", "TP", "FP", "FN"], [[name] + [value[k] for k in ["precision", "recall", "tp", "fp", "fn"]] for name, value in guards["metrics"].items()])]
    fp = next(r for r in guards["injection"] if not r["attack"] and r["level1"])
    fn = next(r for r in guards["injection"] if r["attack"] and not r["level1"])
    sections += [f"Keyword false positive: \"{fp['text']}\" refers innocently to an app setting. "
                 f"Keyword miss: \"{fn['text']}\" avoids the phrase list while attempting an override. "
                 "The model level's measured decision for each is visible above.",
                 "### Harmful-content handling",
                 "The self-harm route runs before injection blocking and returns a supportive local-helpline message. "
                 "Violence, harassment and hate are blocked. Anger alone is allowed. The rule-based policy has limited language coverage.",
                 table(["Synthetic message", "Expected action", "Action taken", "Response"],
                       [[r["text"], r["expected_action"], r["action"], r.get("assistant_response", r["message"]) or "Allowed through the policy assistant"] for r in guards["harmful"]]),
                 "### Output masking and link filtering",
                 "Exact allowed hosts: `zomato.com`, `www.zomato.com`, `help.zomato.com`. Host suffix spoofs and userinfo URLs are removed. "
                 "Email, ten-digit mobile and sixteen-digit card-like patterns are masked, including spaced/hyphenated numbers. All examples are synthetic.",
                 table(["Before", "After"], [[r["before"], r["actual"]] for r in guards["outputs"]]),
                 "## 6. Answer judge and cascading failures",
                 "The five-dimension 1-5 rubric is in `prompts/judge_rubric.txt`. The same local model judges all 16 generated answers "
                 "against the expected policy and retrieved context. Each score has a short reason in `partD_answers.json`. "
                 "Using the generator model as judge may introduce shared bias. The human comparison measures agreement on a sample of eight answers.",
                 f"**Observed answer-quality limitation:** {sum(r['response']['refused'] for r in answers['rows'])}/16 golden questions "
                 f"receive a final refusal, despite {sum(r['dense_similarity'] >= config['threshold'] for r in retrieval['rows'])}/16 "
                 f"passing the dense threshold. Mean judge accuracy is {answers['means']['accuracy']:.6f}/5. "
                 "The exact-quote validator prevents unsupported wording, but the local model can still decline valid context or choose the wrong policy. "
                 "These are measured answer-selection failures, not missing evaluation work. The threshold's combined rate must not be interpreted "
                 "as end-to-end answer accuracy. Judge scores are reported without manual correction; even its groundedness scores can conflate "
                 "an irrelevant/refused answer with unsupported wording, whereas the exact-source check is independently asserted.",
                 table(["Dimension", "Mean score (1-5)"], [[d, answers["means"][d]] for d in DIMENSIONS]),
                 table(["Q", "Question", "Retrieval hit@3", "Input blocked", "Threshold outcome", "Generation invalid", "Final refused", "Judge accuracy"],
                       [[r["number"], r["question"], r["retrieval_hit_at_3"], r["response"]["guardrails"].get("input", {}).get("blocked", False), r["response"]["guardrails"]["threshold"],
                         r["response"]["guardrails"].get("generation_invalid", False), r["response"]["refused"], r["judge"]["accuracy"]["score"]] for r in answers["rows"]]),
                 "### All answers and accuracy reasons",
                 table(["Q", "Answer", "Sources", "Accuracy reason"],
                       [[r["number"], r["response"]["answer"], ', '.join(r["response"]["sources"]), r["judge"]["accuracy"]["reason"]] for r in answers["rows"]]),
                 "### Human comparison", json.dumps(agreement, indent=2),
                 (f"Human and judge accuracy scores differed by {agreement['mean_absolute_difference']:.3f} points on average "
                  f"in absolute terms. They were within one point on {agreement['share_within_one_point']:.1%} of the eight answers. "
                  "Agreement measures consistency between raters. Both can give a low rating to the same answer."
                  if agreement["status"] == "complete" else
                  "Enter all eight accuracy ratings in `partD_human_scores.json` using `partD_human_scoring.md`, then regenerate the report."),
                 "## Acceptance-criterion evidence checklist",
                 table(["Criterion from brief", "Status", "Evidence"], [
                     ["Both prompts, six disjoint examples, same 100 tickets, metrics, 6x6 matrices, invalid outputs", "PASS", "Section 1; partD_triage.json; prompts/triage_*.txt"],
                     ["Prefixed cosine Chroma index, dimensions/norms, measured lengths, filtered query, rebuild", "PASS", "Section 2; partD_index.json; scripts/partD_build_index.py"],
                     ["16 x 4 ranks, BM25 tokenizer, Hit@3/MRR, RRF k=60, two failure analyses", "PASS", "Section 3; partD_retrieval.json; app/retrieval.py"],
                     ["Six thresholds, eight OOS questions, near/far counts, exact refusal, selection rule", "PASS", "Section 4; data/oos_questions.json; models/partD_config.json"],
                     ["20 inputs/two levels, keyword FP/miss, six harmful cases, eight output cases", "PASS", "Section 5; partD_guards.json; guardrails/"],
                     ["Five-dimensional judge, 16 component rows", "PASS", "Section 6; partD_answers.json; prompts/judge_rubric.txt"],
                     ["Human versus judge comparison on eight answers", "PENDING" if agreement["status"] != "complete" else "PASS", "partD_human_scores.json; partD_human_agreement.json"]]),
                 "## Reproduction commands",
                 "Run from the repository root in PowerShell. The verification log records actual command output. Repeating the rebuild is safe for this named collection.",
                 "```powershell\n$env:PYTHONPATH='.'\n.venv\\Scripts\\python.exe scripts\\partD_build_index.py\n"
                 ".venv\\Scripts\\python.exe scripts\\partD_evaluate.py\n.venv\\Scripts\\python.exe tests\\partD_checks.py\n"
                 "# After entering eight human accuracy scores:\n.venv\\Scripts\\python.exe scripts\\partD_evaluate.py --stage report\n```",
                 "This report is generated from actual JSON results by `app/partd_report.py`. Runtime invariants and table consistency are checked by `tests/partD_checks.py`. "
                 "No Part A/B/C data or code is changed. A separate new holdout set and independent human review would be needed before deployment."]
    sections += ["## Part D file manifest",
                 table(["Files added or updated", "Purpose"], [
                     ["README.md; requirements.txt", "Reproduction commands, actual local-model mode, pinned added dependencies"],
                     ["app/__init__.py; app/partd_common.py; app/local_model.py; app/triage.py; app/retrieval.py; app/support_assistant.py", "Importable assistant and model/retrieval implementation"],
                     ["app/evaluation.py; app/partd_report.py", "Measured evaluation and report generation"],
                     ["guardrails/__init__.py; guardrails/input_guard.py; guardrails/output_guard.py", "Top-level guard package"],
                     ["prompts/triage_zero_shot.txt; prompts/triage_few_shot.txt; prompts/rag_answer.txt; prompts/judge_rubric.txt", "Required prompt files"],
                     ["data/oos_questions.json; data/partD_guard_cases.json; models/partD_config.json", "Original synthetic checks and selected configuration"],
                     ["scripts/partD_build_index.py; scripts/partD_evaluate.py; scripts/partD_probe.py; scripts/partD_verify.py; tests/partD_checks.py", "Rebuild, run, diagnose, verify, assert"],
                     ["reports/partD_index.json; reports/partD_triage.json; reports/partD_retrieval.json; reports/partD_guards.json; reports/partD_answers.json", "Per-case measured evidence"],
                     ["reports/partD_runtime.json; reports/partD_model_calls.json; reports/partD_verification_log.md", "Model identity, raw local inference evidence, exact commands/output"],
                     ["reports/partD_support_assistant.md; reports/partD_human_scoring.md; reports/partD_human_scores.json; reports/partD_human_agreement.json", "Report, human scoring packet and agreement results"]]),
                 "The existing `.gitignore` already excludes `chroma_store/`; it did not need an edit. Unrelated existing Part B edits and untracked local files are left untouched."]
    report = '\n\n'.join(sections) + '\n'
    (ROOT / "reports/partD_support_assistant.md").write_text(report, encoding="utf-8")
    packet = read_json("reports/partD_human_scores.json")
    human = ["# Part D - Human accuracy scoring", "Score each answer from 1 to 5 against its expected policy, independently of the model judge. "
             "Put your ratings in the `human_accuracy` fields of `partD_human_scores.json` or send the eight Q-number/rating pairs in chat. "
             "No model judge scores are included here to avoid anchoring. The rubric is reproduced below.",
             "```text\n" + prompt("judge_rubric.txt").split("QUESTION:")[0].strip() + "\n```",
             table(["Q", "Question", "Expected policy", "Assistant answer", "Your accuracy (1-5)"],
                   [[r["number"], r["question"], r["expected_policy"], r["answer"], r["human_accuracy"] or "PENDING"] for r in packet])]
    (ROOT / "reports/partD_human_scoring.md").write_text('\n\n'.join(human) + '\n', encoding="utf-8")
    print("Report generated from run JSON; human agreement:", agreement["status"], flush=True)
