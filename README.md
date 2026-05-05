# Lupa — RAG Evaluation Framework

[![PyPI](https://img.shields.io/pypi/v/rageval)](https://pypi.org/project/rageval/)
![Status](https://img.shields.io/badge/status-v0.1_week_1-yellow)
![License](https://img.shields.io/badge/license-MIT-blue)

A framework-agnostic, fully local RAG evaluation library. Evaluate Retrieval-Augmented Generation pipelines end-to-end — works with LangChain, LlamaIndex, or any custom implementation. No API keys required for core metrics.

```bash
pip install rageval
```

---

## Why Lupa

- **Framework-agnostic** — plug in any pipeline with a single function signature
- **Fully local** — no OpenAI, no API keys for core metrics; all evaluation runs on-device
- **No redundant inference** — the evaluator owns the pipeline loop; metrics receive cached outputs, preventing N × API calls per metric
- **Fail loudly** — wrong signatures, missing fields, and unknown metric names all raise clear exceptions
- **Lazy model loading** — no downloads on import, only on first metric call

---

## Interface Contract

Your pipeline must match this signature:

```python
fn(query: str) -> tuple[list[str], str]
#                        ↑              ↑
#               retrieved_chunks      answer
```

That's it. Lupa handles the rest.

---

## Public API

```python
rageval.evaluate(pipeline_fn, dataset, metrics, threshold=0.5) -> Results
rageval.compare(baseline, new, save=None, regression_threshold=0.03) -> ComparisonReport
rageval.generate_dataset(documents, n_questions=50, llm="openai") -> list[dict]
```

### Results

```python
results.report()          # prints markdown summary to console
results.save(path)        # saves markdown report to file
results.to_json(path)     # saves raw per-example scores as JSON
```

Every metric returns both an **aggregate float** and a **per-example breakdown**.

---

## Available Metrics

| Metric | Method | API required | Status |
|---|---|---|---|
| `latency` | Wall-clock p50 / p90 / p99 via NumPy | No | ✅ Week 1 |
| `retrieval_precision` | Cosine similarity with `all-MiniLM-L6-v2` + distractor filtering | No | ✅ Week 1 |
| `faithfulness` | DeBERTa NLI + BERTScore | No | ⏳ Week 2 |
| `answer_relevance` | BERTScore | No | ⏳ Week 2 |

> **Latency note:** p50 is used as the primary aggregate (not mean). p90 and p99 are preserved in the raw JSON output.

---

## Quick Start

```python
import rageval

def my_pipeline(query: str) -> tuple[list[str], str]:
    # your retrieval + generation logic
    return chunks, answer

results = rageval.evaluate(
    pipeline_fn=my_pipeline,
    dataset="rageval-financialqa-mini",
    metrics=["latency", "retrieval_precision"],
    threshold=0.5
)

results.report()              # prints markdown to console
results.save("report.md")     # saves to file
results.to_json("scores.json")
```

### Compare Two Pipelines

```python
report = rageval.compare(
    baseline=baseline_pipeline,
    new=new_pipeline,
    save="comparison.md",
    regression_threshold=0.03
)
```

---

## Built-in Dataset

**`rageval-financialqa-mini`** — 10 hand-curated financial Q&A examples with realistic distractor documents, ready to use out of the box.

### Dataset Format

```json
{
  "query": "string",
  "ground_truth_answer": "string",
  "relevant_document_ids": ["doc_001"],
  "documents": {
    "doc_001": { "content": "string", "is_distractor": false },
    "doc_002": { "content": "string", "is_distractor": true }
  }
}
```

Custom datasets follow the same schema and can be loaded directly via `rageval.evaluate(dataset=your_list)`.

---

## Project Structure

```
rageval/
├── evaluator.py              # evaluate() — pipeline loop + metric dispatch
├── report.py                 # Results object — markdown/JSON output
├── metrics/
│   ├── latency.py            # ✅ p50/p90/p99 wall-clock timing
│   ├── retrieval.py          # ✅ cosine similarity precision
│   ├── faithfulness.py       # ⏳ Week 2 — DeBERTa NLI
│   └── relevance.py          # ⏳ Week 2 — BERTScore
├── datasets/
│   ├── loader.py             # ✅ built-in + custom dataset loader
│   ├── generator.py          # ⏳ Week 4 — LLM-based dataset generation
│   └── builtin/
│       └── financialqa_mini.json
└── models/
    └── loader.py             # ✅ lazy all-MiniLM-L6-v2 loader
```

---

## Dependencies

```
sentence-transformers==2.7.0
torch==2.3.0
transformers==4.41.0
bert-score==0.3.13
numpy==1.26.4
rich==13.7.1
```

No LangChain. No OpenAI in core.

---

## Roadmap

| Week | Deliverable |
|---|---|
| ✅ Week 1 | `latency`, `retrieval_precision`, `Results`, built-in dataset |
| ⏳ Week 2 | `faithfulness` (DeBERTa NLI + BERTScore), `answer_relevance` |
| ⏳ Week 3 | `rageval.compare()` regression detection |
| ⏳ Week 4 | `rageval.generate_dataset()` — LLM-based synthetic Q&A generation |

---

## License

*Add your license here.*
