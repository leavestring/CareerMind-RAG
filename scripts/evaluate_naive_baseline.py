import argparse
import json
from contextlib import closing, nullcontext
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

from qdrant_client import QdrantClient

import ask
from chat_model import LOCAL_MODEL
from evaluate_answers import check_answer, load_documents, matches, resolve_citations
from pipeline_io import write_output
from search_documents import (
    DEFAULT_CANDIDATES, DEFAULT_TOP_K, fuse_candidates, load_reranker, load_search_index,
    rerank_candidates, retrieve_candidates,
)


MODES = ("naive", "dense_bge", "current")


def dense_evidence(question, data_dir, model_dir, threads):
    started = perf_counter()
    encoder, store, collection = load_search_index(data_dir, model_dir, threads)
    with closing(QdrantClient(path=str(store))) as db:
        candidates = retrieve_candidates(db, collection, encoder, question, DEFAULT_CANDIDATES)
    naive = ask.evidence_from_candidates(candidates, data_dir, DEFAULT_TOP_K, 1)
    naive_seconds = perf_counter() - started

    if candidates:
        reranker = load_reranker(model_dir, threads, 4)
        ranked = fuse_candidates(rerank_candidates(reranker, question, candidates))
    else:
        ranked = []
    dense_bge = ask.evidence_from_candidates(ranked, data_dir, DEFAULT_TOP_K, 1)
    return (naive, naive_seconds), (dense_bge, perf_counter() - started)


def evaluate(case, groups, mode, chat, documents, data_dir, retrieval_seconds):
    question = case["question"]
    passages = [item for _, group in groups for item in group]
    evidence_paths = [Path(item["path"]).relative_to(data_dir).as_posix() for item in passages]
    evidence_checks = {
        rule["name"]: any(path == rule["path"] and matches(item["text"], rule["evidence"])
                          for path, item in zip(evidence_paths, passages, strict=True))
        for rule in case.get("checks", [])
    }
    result = {"expected_evidence": evidence_checks, "retrieved_paths": list(dict.fromkeys(evidence_paths)),
              "retrieval_seconds": round(retrieval_seconds, 3)}
    started = perf_counter()
    try:
        if mode == "current":
            answer = ask.answer_question(question, groups, lambda: nullcontext(chat), 800)
        elif passages:
            with patch.object(ask, "schedule_excerpt", return_value=[]):
                answer = ask.generate_answer(chat, question, passages, 800)
        else:
            answer = ask.answer_result(question, {}, [], "insufficient")
        citations = resolve_citations(answer, documents, data_dir)
        checks = check_answer(case, answer, citations)
        result.update(
            passed=all(checks.values()), checks=checks, answer=answer["answer"],
            answer_mode=answer["answer_mode"], cited_paths=[item["path"] for item in citations.values()],
        )
    except (OSError, RuntimeError, ValueError, KeyError, TypeError) as error:
        result.update(passed=False, error=str(error))
    result["elapsed_seconds"] = round(retrieval_seconds + perf_counter() - started, 3)
    return result


def summarize(rows, mode):
    results = [row[mode] for row in rows]
    expected = [value for result in results for value in result["expected_evidence"].values()]
    resolved = [result for row, result in zip(rows, results, strict=True) if not row["expect_insufficient"]]
    insufficient = [result for row, result in zip(rows, results, strict=True) if row["expect_insufficient"]]
    return {
        "total": len(results),
        "passed": sum(result["passed"] for result in results),
        "answerable_total": len(resolved),
        "answerable_passed": sum(result["passed"] for result in resolved),
        "insufficient_total": len(insufficient),
        "insufficient_passed": sum(result["passed"] for result in insufficient),
        "expected_evidence_checks_passed": sum(expected),
        "expected_evidence_checks_total": len(expected),
        "errors": sum("error" in result for result in results),
        "median_retrieval_seconds": median(result["retrieval_seconds"] for result in results),
        "median_elapsed_seconds": median(result["elapsed_seconds"] for result in results),
    }


def main():
    parser = argparse.ArgumentParser(description="Compare a naive CareerMind baseline with BGE and current QA.")
    parser.add_argument("--data-dir", type=Path, default=ask.ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ask.ROOT / "models")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data_dir, model_dir = args.data_dir.resolve(), args.model_dir.resolve()
    cases = json.loads((data_dir / "answer_eval_cases.json").read_text(encoding="utf-8"))
    index = json.loads((data_dir / "processed" / "embedding_report.json").read_text(encoding="utf-8"))
    documents = load_documents(data_dir)
    results = []
    with ask.local_chat_model(model_dir, args.threads, 90) as chat:
        for index_in_run, case in enumerate(cases):
            question = case["question"]
            naive, dense_bge = dense_evidence(question, data_dir, model_dir, args.threads)
            started = perf_counter()
            current = ask.select_evidence(question, data_dir, model_dir, args.threads,
                                          DEFAULT_TOP_K, DEFAULT_CANDIDATES, None, False)
            variants = {
                "naive": ([(None, naive[0])], naive[1]),
                "dense_bge": ([(None, dense_bge[0])], dense_bge[1]),
                "current": (current, perf_counter() - started),
            }
            row = {"id": case["id"], "question": question,
                   "expect_insufficient": bool(case.get("expect_insufficient"))}
            offset = index_in_run % len(MODES)
            for mode in MODES[offset:] + MODES[:offset]:
                groups, seconds = variants[mode]
                row[mode] = evaluate(case, groups, mode, chat, documents, data_dir, seconds)
            results.append(row)
            print(case["id"], {mode: row[mode]["passed"] for mode in MODES}, flush=True)

    report = {
        "collection": index["database"]["collection"],
        "cases": "data/answer_eval_cases.json",
        "generator": LOCAL_MODEL,
        "top_k": DEFAULT_TOP_K,
        "candidate_count": DEFAULT_CANDIDATES,
        "modes": {
            "naive": "Original query, E5/Qdrant top 5, general cited generation, no JD fallback.",
            "dense_bge": "E5 top 20, E5+BGE score fusion, top 5, same generation as naive.",
            "current": "Production evidence selection and answer workflow. Top 5 applies per query group.",
        },
        "summary": {mode: summarize(results, mode) for mode in MODES},
        "results": results,
    }
    write_output(args.output.resolve(), [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
