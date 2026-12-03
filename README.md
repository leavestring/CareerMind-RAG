# CareerMind

[English](README.md) · [简体中文](README.zh-CN.md)

CareerMind is a retrieval-augmented career assistant for university students. It helps students compare internships and graduate roles, check eligibility and availability requirements, and prepare for interviews and applications. Answers cite the recruiting snapshots or preparation material they use.

## Dataset and technical write-up

- [CareerMind Job RAG on Hugging Face](https://huggingface.co/datasets/leavestring/careermind-job-rag-synthetic): 8 synthetic documents and 12 Chinese evaluation cases with evidence labels and a bilingual dataset card. This is a starter set, separate from the historical benchmarks below.
- [When Retrieval Gets It Right but the Answer Is Wrong](https://huggingface.co/datasets/leavestring/careermind-job-rag-synthetic/blob/main/careermind-rag-case-study.md): a technical write-up in Chinese with an English abstract, comparing naive RAG, BGE reranking, and the full CareerMind workflow.

## Recruiting data freshness

ChatGPT Dot is scheduled to maintain this repository's recruiting data weekly on a cloud computer. Each pass checks official employer pages and looks for relevant new roles. New or changed records go through source logging, summary cleaning, chunking, E5 embedding and a Qdrant rebuild, followed by regression checks before a GitHub update. The generated index and model weights are not committed.

For explicit availability questions, the CLI and Web UI bypass text generation. Current-role searches distinguish suitable postings verified open within seven days from clearly labeled, unverified leads. Expired and closed postings are excluded from both. Cited job snapshots also carry a notice when their availability is unverified or closed. A named posting can be checked on demand when its exact saved Apple job link is supported; blocked, unsupported or ambiguous checks are shown as unverified. An on-demand check does not rewrite the shared corpus; the weekly job handles updates.

A dated posting snapshot is useful for interview prep but does not prove the role is accepting applications. A role is not treated as currently open without recent, explicit confirmation from its employer; an unreachable or ambiguous page is **unverified**, not evidence of closure. Confirmed expired postings with no remaining reference or regression value may be removed from the active corpus. Keep useful historical snapshots and the fixed benchmark cases separate from current availability.

## How it works

1. **Load and clean.** Import files through the Web UI or put them in [`data/raw/`](data/raw/). The [document loader](scripts/load_documents.py) parses PDF, DOCX, Markdown, HTML, Jupyter notebooks, and TXT. It cleans the text, preserves source and page or cell information where available, and writes `documents.jsonl`. Scan-only PDFs require OCR before import.
2. **Chunk and index.** Split along paragraph and sentence boundaries with bounded overlap, then write `chunks.jsonl`. [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) embeds passages and queries as 384-dimensional vectors. Local Qdrant stores the passage vectors and source metadata.
3. **Plan and retrieve.** Route the question, split multi-role or multi-topic queries, and apply job eligibility filters where appropriate. Retrieve with BM25 and the original query vector, adding an expanded-query vector channel when a rule matches. Merge the candidate lists with RRF.
4. **Rerank.** [BGE Reranker Base](https://huggingface.co/Xenova/bge-reranker-base) scores each query–passage pair. The final ranking combines normalized BGE and RRF scores at 55% and 45%.
5. **Answer with citations.** Add parent context to selected passages when useful, then build a cited answer from the evidence. Generation can use [local Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) or an OpenAI-compatible endpoint.

E5 and BGE run locally on CPU via ONNX Runtime. The repository includes the model integration code. The pinned weights are downloaded on first use and cached in `models/`.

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

- The public demo includes 18 short, source-attributed summaries. Verify availability with the employer before applying.
- Local generation on Windows x64 and Linux x86_64 downloads a Qwen model of about 1.1 GB and a checksum-verified llama.cpp runtime.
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

## License

CareerMind-RAG's original source code is licensed under the [MIT License](LICENSE).
Third-party model weights and source materials follow their respective terms. Demo data sources are listed in [the source manifest](data/sources.json).
