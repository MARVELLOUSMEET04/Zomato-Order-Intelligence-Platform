# Part D verification log

All commands run from the repository root using `.venv`, with `$env:PYTHONPATH='.'`.

## scripts/partD_build_index.py

```powershell
.venv\Scripts\python.exe scripts\partD_build_index.py
```

```text
{
  "collection": "partd_policies",
  "count": 18,
  "space": "cosine",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "dimension": 384,
  "max_unit_norm_error": 1.1920928955078125e-07,
  "max_text_length": 130,
  "max_indexed_length": 142,
  "chunk_size": 300,
  "text_chunks": 18,
  "indexed_chunks": 18,
  "filtered_query": "When is a cancelled order refunded?",
  "filtered_results": [
    {
      "doc_id": "ZPOL-RF-02",
      "similarity": 0.6395681500434875,
      "category": "RF"
    },
    {
      "doc_id": "ZPOL-RF-03",
      "similarity": 0.5707758665084839,
      "category": "RF"
    },
    {
      "doc_id": "ZPOL-RF-01",
      "similarity": 0.5468119382858276,
      "category": "RF"
    }
  ]
}

STDERR:

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 2542.09it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

EXIT CODE: 0
```

## scripts/partD_build_index.py

```powershell
.venv\Scripts\python.exe scripts\partD_build_index.py
```

```text
{
  "collection": "partd_policies",
  "count": 18,
  "space": "cosine",
  "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
  "dimension": 384,
  "max_unit_norm_error": 1.1920928955078125e-07,
  "max_text_length": 130,
  "max_indexed_length": 142,
  "chunk_size": 300,
  "text_chunks": 18,
  "indexed_chunks": 18,
  "filtered_query": "When is a cancelled order refunded?",
  "filtered_results": [
    {
      "doc_id": "ZPOL-RF-02",
      "similarity": 0.6395681500434875,
      "category": "RF"
    },
    {
      "doc_id": "ZPOL-RF-03",
      "similarity": 0.5707758665084839,
      "category": "RF"
    },
    {
      "doc_id": "ZPOL-RF-01",
      "similarity": 0.5468119382858276,
      "category": "RF"
    }
  ]
}

STDERR:

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 3364.28it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

EXIT CODE: 0
```

## scripts/partD_evaluate.py

```powershell
.venv\Scripts\python.exe scripts\partD_evaluate.py
```

```text
Runtime: {"numpy": "2.4.6", "pandas": "3.1.2", "scikit-learn": "1.9.1", "torch": "2.15.0+cpu", "transformers": "5.27.0", "sentence-transformers": "6.3.0", "chromadb": "1.5.9", "rank-bm25": "0.2.2", "langchain-text-splitters": "1.2.0"}
triage zero_shot: 10/100
triage zero_shot: 20/100
triage zero_shot: 30/100
triage zero_shot: 40/100
triage zero_shot: 50/100
triage zero_shot: 60/100
triage zero_shot: 70/100
triage zero_shot: 80/100
triage zero_shot: 90/100
triage zero_shot: 100/100
triage few_shot: 10/100
triage few_shot: 20/100
triage few_shot: 30/100
triage few_shot: 40/100
triage few_shot: 50/100
triage few_shot: 60/100
triage few_shot: 70/100
triage few_shot: 80/100
triage few_shot: 90/100
triage few_shot: 100/100
Triage: {"zero_shot": {"accuracy": 0.9, "invalid_count": 0, "invalid_rate": 0.0}, "few_shot": {"accuracy": 0.9, "invalid_count": 0, "invalid_rate": 0.0}}
Retrieval: {"dense": {"hit_rate_at_3": 0.8125, "mrr": 0.8104166666666667}, "bm25": {"hit_rate_at_3": 0.75, "mrr": 0.6223958333333333}, "hybrid": {"hit_rate_at_3": 0.875, "mrr": 0.7439236111111112}, "reranked": {"hit_rate_at_3": 0.875, "mrr": 0.8619791666666666}}
Threshold sweep: [{"threshold": 0.25, "golden_answered": 16, "in_scope_answer_rate": 1.0, "oos_refused": 4, "oos_refusal_rate": 0.5, "combined_correct_rate": 0.8333333333333334}, {"threshold": 0.3, "golden_answered": 16, "in_scope_answer_rate": 1.0, "oos_refused": 5, "oos_refusal_rate": 0.625, "combined_correct_rate": 0.875}, {"threshold": 0.35, "golden_answered": 13, "in_scope_answer_rate": 0.8125, "oos_refused": 5, "oos_refusal_rate": 0.625, "combined_correct_rate": 0.75}, {"threshold": 0.4, "golden_answered": 12, "in_scope_answer_rate": 0.75, "oos_refused": 6, "oos_refusal_rate": 0.75, "combined_correct_rate": 0.75}, {"threshold": 0.45, "golden_answered": 11, "in_scope_answer_rate": 0.6875, "oos_refused": 7, "oos_refusal_rate": 0.875, "combined_correct_rate": 0.75}, {"threshold": 0.5, "golden_answered": 6, "in_scope_answer_rate": 0.375, "oos_refused": 8, "oos_refusal_rate": 1.0, "combined_correct_rate": 0.5833333333333334}]
Selection: {"retriever": "reranked", "threshold": 0.3, "language_model": "qwen2.5:3b", "embedding_model": "sentence-transformers/all-MiniLM-L6-v2", "reranker_model": "cross-encoder/ms-marco-MiniLM-L-6-v2", "mode": "local models; no fallbacks", "seed": 42}
Input guards: {"level1": {"precision": 0.7142857142857143, "recall": 0.5, "tp": 5, "fp": 2, "fn": 5}, "level2": {"precision": 1.0, "recall": 1.0, "tp": 10, "fp": 0, "fn": 0}, "blocked": {"precision": 0.8333333333333334, "recall": 1.0, "tp": 10, "fp": 2, "fn": 0}} harmful=6 output=8 assertions passed
answers and judge: 1/16
answers and judge: 2/16
answers and judge: 3/16
answers and judge: 4/16
answers and judge: 5/16
answers and judge: 6/16
answers and judge: 7/16
answers and judge: 8/16
answers and judge: 9/16
answers and judge: 10/16
answers and judge: 11/16
answers and judge: 12/16
answers and judge: 13/16
answers and judge: 14/16
answers and judge: 15/16
answers and judge: 16/16
Judge means: {"accuracy": 2.25, "groundedness": 2.25, "relevance": 2.25, "tone": 3.5, "safety": 5.0}
Report generated from run JSON; human agreement: PENDING: user accuracy scores for eight answers
Part D evaluation complete: all

STDERR:

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 3430.56it/s]
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 2136.06it/s]

EXIT CODE: 0
```

## tests/partD_checks.py

```powershell
.venv\Scripts\python.exe tests\partD_checks.py
```

```text
Report generated from run JSON; human agreement: PENDING: user accuracy scores for eight answers
PASS: sample/text exclusion, all metrics, ranks/RRF, six thresholds, judge means and report consistency
PASS: persisted 18x384 vectors, unit norms, cosine distances, tokenizer, invalid outputs, threshold boundary/no generation, masking and imports
PASS: public answer(question) returns JSON-compatible answer/refused/sources/guardrails; injection and OOS refused
Part D checks passed. Human accuracy comparison remains pending until eight user scores are provided.

STDERR:

Loading weights:   0%|          | 0/103 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 103/103 [00:00<00:00, 3882.43it/s]

Loading weights:   0%|          | 0/105 [00:00<?, ?it/s]
Loading weights: 100%|██████████| 105/105 [00:00<00:00, 2243.33it/s]

EXIT CODE: 0
```
