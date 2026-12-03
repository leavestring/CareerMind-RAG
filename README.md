# CareerMind

[English](README.md) · [简体中文](README.zh-CN.md)

CareerMind is a retrieval-augmented career assistant for university students. It helps students compare internships and graduate roles, check eligibility and availability requirements, and prepare for interviews and applications. Answers cite the recruiting snapshots or preparation material they use.

## How it works

1. **Index.** Parse and clean source files, split text at paragraph and sentence boundaries with bounded overlap, then store multilingual E5 embeddings and source metadata in local Qdrant.
2. **Plan the query.** Route by intent, split multi-role or multi-topic questions, extract job constraints, and apply rule-based query expansion when a rule matches. For structured job searches, exclude explicitly incompatible roles and flag missing conditions for verification.
3. **Retrieve and rank.** Run BM25 and dense retrieval over the original query, with a third dense channel when expansion applies. Merge candidates with reciprocal rank fusion (RRF), then rerank with BGE. The default final score combines normalized BGE and RRF scores at 55% and 45%.
4. **Assemble evidence and answer.** Expand selected child passages into a bounded parent context for supported scenarios. Generate or extract a cited answer and validate the cited passages and stated durations.

The project includes a Chinese-language browser UI, a CLI, batch document import, and evaluation scripts. Generation can use local Qwen on Windows x64 or an OpenAI-compatible endpoint.

## Quick start

Python 3.13 and Windows PowerShell were used for verification. Run these commands from the repository root.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -X utf8 scripts\load_documents.py
.\.venv\Scripts\python.exe -X utf8 scripts\split_documents.py
.\.venv\Scripts\python.exe -X utf8 scripts\embed_chunks.py
.\.venv\Scripts\python.exe -X utf8 scripts\web_app.py
```

Open [CareerMind at localhost](http://127.0.0.1:8765). Try **“我学会计，在杭州，每周能到岗三天，运营和财务实习都能看。”**

- The public demo includes 15 short, source-attributed summaries. Job entries are historical snapshots, so verify availability with the employer before applying.
- The first indexing or ranking run fetches the pinned model assets. Local generation downloads a Qwen model of about 1.1 GB and a llama.cpp runtime when first needed.
- API mode sends the question and selected evidence to the configured provider. Use the local model if the evidence needs to stay on your computer.
- Import your own documents through the local UI, or place them under `data/raw/` and repeat the indexing steps.

### CLI and evaluation

```powershell
.\.venv\Scripts\python.exe -X utf8 scripts\ask.py "上海大学的大学生求职简历样例中，教育背景怎么排？"
.\.venv\Scripts\python.exe -X utf8 scripts\search_documents.py "杭州应届核算会计要求哪些专业？" --compare
.\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
```

The demo ships with 4 ranking cases and 12 answer cases. Use [the ranking evaluator](scripts/evaluate_retrieval.py) and [the answer evaluator](scripts/evaluate_answers.py) to run them after indexing. The historical ablations require the corresponding full source corpus and case set.

## Iteration and measured results

These development benchmarks used 46 sources and 1,034 vectors. The public demo ships with a smaller corpus. Each row uses the stated comparison and sample size.

### End-to-end QA on 16 fixed business cases

| Metric | Naive RAG | Dense + BGE | Current workflow |
| --- | ---: | ---: | ---: |
| Cases passing all checks | 3/16 | 3/16 | **16/16** |
| Answerable cases passing | 3/12 | 3/12 | **12/12** |
| Insufficient-evidence cases handled correctly | 0/4 | 0/4 | **4/4** |
| Expected evidence rules covered | 17/17 | 17/17 | 17/17 |

The QA test checks required facts, citations, eligibility status, and the handling of insufficient evidence. The largest gains here came from turning retrieved passages into answers that satisfied those business checks.

### Ranking and feature ablations

| Change | Sample | Before → after |
| --- | --- | --- |
| First BGE reranking iteration | 12 ranking cases on the early corpus | Hit@5 **10/12 → 11/12**. MRR@5 **0.683 → 0.686**. |
| Hybrid candidate retrieval and final ranking | 16 ranking cases | Dense-only → RRF + BGE retained **14/16 Hit@5** and moved MRR@5 **0.731 → 0.736**. The prior dense + BGE fusion scored **0.752** on this set. |
| Rule-based query expansion | 16 ranking cases | Turning expansion on changed Hit@5 **15/16 → 14/16** and MRR@5 **0.7573 → 0.7365**. |
| Rule routing and query decomposition | 6 cases, 8 evidence rules | Top-five evidence coverage stayed **8/8**. Rule-level MRR@5 improved **0.7708 → 0.7917**. |
| Job eligibility prefilter | 3 conflicting-eligibility cases | Fixed-case pass count **0/3 → 3/3**, covering weekly availability, summer availability, and graduation year. |
| Selective parent-context expansion | 16 QA cases | Both modes passed **16/16**. Expansion triggered for **1/16** cases, and total selected evidence grew from **10,144 to 14,385 characters**. |

[Benchmark data](benchmarks/historical-results.json) · [Naive QA baseline](scripts/evaluate_naive_baseline.py) · [Query ablation](scripts/evaluate_query_optimization.py)
