import argparse
import json
from contextlib import closing
from itertools import islice, zip_longest
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from qdrant_client import QdrantClient

import ask
from evaluate_answers import matches
from evaluate_retrieval import relevant, summarize
from pipeline_io import write_output
from recall_channels import expand_query
from search_documents import (
    DEFAULT_CANDIDATES, DEFAULT_TOP_K, fuse_candidates, load_reranker, load_search_index,
    rerank_candidates, retrieve_multichannel,
)


ROUTED_CASES = {
    "jd_fact", "compare_roles", "project_interview",
    "cross_campus_process", "cross_resume_example", "cross_interview_guide",
}


def expansion_ablation(cases, encoder, store, collection, reranker):
    rows = []
    with closing(QdrantClient(path=str(store))) as db:
        for case in cases:
            question = case["query"]
            expected = case["evidence"]
            expanded = expand_query(question)
            with patch("search_documents.expand_query", return_value=None):
                baseline = retrieve_multichannel(db, collection, encoder, question, DEFAULT_CANDIDATES)
            variants = {"without_expansion": baseline}
            variants["with_expansion"] = (
                retrieve_multichannel(db, collection, encoder, question, DEFAULT_CANDIDATES)
                if expanded else baseline
            )
            row = {"query": question, "split": case.get("split", "development"), "expanded_query": expanded}
            for mode, candidates in variants.items():
                if mode == "with_expansion" and candidates == baseline:
                    row[mode] = row["without_expansion"]
                    continue
                ranked = fuse_candidates(rerank_candidates(reranker, question, candidates))
                row[mode] = {
                    "hit_at_20": any(relevant(candidate, expected) for candidate in candidates),
                    **summarize(ranked, expected, DEFAULT_TOP_K),
                }
            rows.append(row)
            print("expansion", question, row["without_expansion"]["first_relevant_rank"],
                  row["with_expansion"]["first_relevant_rank"], flush=True)
    return rows


def expansion_metrics(rows):
    summary = {}
    for mode in ("without_expansion", "with_expansion"):
        results = [row[mode] for row in rows]
        summary[mode] = {
            "queries": len(results),
            "hit_at_20": sum(result["hit_at_20"] for result in results),
            "hit_at_5": sum(result["first_relevant_rank"] is not None for result in results),
            "mrr_at_5": round(mean(result["reciprocal_rank"] for result in results), 4),
        }
    return summary


def round_robin_passages(groups):
    seen = set()
    for siblings in zip_longest(*(passages for _, passages in groups)):
        for item in siblings:
            if item is None:
                continue
            key = (item["path"], item["page"], item["cell"], item["char_start"], item["char_end"])
            if key not in seen:
                yield item
                seen.add(key)


def score_route(case, groups, data_dir):
    candidates = list(islice(round_robin_passages(groups), DEFAULT_TOP_K))
    passages = [{**item, "path": Path(item["path"]).relative_to(data_dir).as_posix()} for item in candidates]
    ranks = {
        rule["name"]: next((rank for rank, item in enumerate(passages, 1)
                            if item["path"] == rule["path"] and matches(item["text"], rule["evidence"])), None)
        for rule in case["checks"]
    }
    return {
        "groups": len(groups),
        "expected_evidence_ranks": ranks,
        "top_five": [{"path": item["path"], "char_start": item["char_start"], "char_end": item["char_end"]}
                     for item in passages],
    }


def routing_ablation(cases, data_dir, model_dir, threads, index, reranker):
    rows = []
    with (
        patch("search_documents.expand_query", return_value=None),
        patch("ask.expand_evidence_groups", side_effect=lambda groups, *_: groups),
        patch("ask.load_search_index", return_value=index),
        patch("ask.load_reranker", return_value=reranker),
    ):
        for case in cases:
            args = (case["question"], data_dir, model_dir, threads, DEFAULT_TOP_K, DEFAULT_CANDIDATES)
            with patch("ask.role_codes", return_value=[]), patch("ask.interview_topics", return_value=[]):
                # The empty scope also bypasses automatic category rules while searching all categories.
                baseline = ask.select_evidence(*args, category="", no_rerank=False)
            routed = ask.select_evidence(*args, category=None, no_rerank=False)
            without = score_route(case, baseline, data_dir)
            with_route = score_route(case, routed, data_dir)
            rows.append({"id": case["id"], "question": case["question"],
                         "without_routing": without, "with_routing": with_route})
            print("routing", case["id"], list(without["expected_evidence_ranks"].values()),
                  list(with_route["expected_evidence_ranks"].values()), flush=True)
    return rows


def routing_metrics(rows):
    summary = {}
    for mode in ("without_routing", "with_routing"):
        by_question = [list(row[mode]["expected_evidence_ranks"].values()) for row in rows]
        ranks = [rank for group in by_question for rank in group]
        summary[mode] = {
            "queries": len(by_question),
            "queries_with_all_rules_in_top_5": sum(all(rank is not None for rank in group) for group in by_question),
            "rules_total": len(ranks),
            "rules_in_top_5": sum(rank is not None for rank in ranks),
            "rule_mrr_at_5": round(mean(1 / rank if rank else 0 for rank in ranks), 4),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description="Measure CareerMind query expansion and routing separately.")
    parser.add_argument("--data-dir", type=Path, default=ask.ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ask.ROOT / "models")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data_dir, model_dir = args.data_dir.resolve(), args.model_dir.resolve()
    retrieval = json.loads((data_dir / "retrieval_eval.json").read_text(encoding="utf-8"))
    answers = json.loads((data_dir / "answer_eval_cases.json").read_text(encoding="utf-8"))
    routed = [case for case in answers if case["id"] in ROUTED_CASES]
    if {case["id"] for case in routed} != ROUTED_CASES:
        raise ValueError("The routing benchmark requires the six named CareerMind cases.")
    index = load_search_index(data_dir, model_dir, args.threads)
    reranker = load_reranker(model_dir, args.threads, 4)
    expansion = expansion_ablation(retrieval, *index, reranker)
    routing = routing_ablation(routed, data_dir, model_dir, args.threads, index, reranker)
    report = {
        "collection": index[2], "candidate_limit": DEFAULT_CANDIDATES, "output_limit": DEFAULT_TOP_K,
        "expansion": {
            "method": "Toggle rule-based query expansion on the full retrieval benchmark. Keep BM25, original query E5, RRF and BGE identical.",
            "all": expansion_metrics(expansion),
            "expansion_rule_triggered": expansion_metrics([row for row in expansion if row["expanded_query"]]),
            "results": expansion,
        },
        "routing": {
            "method": "Compare unscoped original queries to the normal rules, using the same RRF and BGE. Disable expansion and parent context in both. Interleave grouped results into one deduplicated top five for comparison.",
            "summary": routing_metrics(routing), "results": routing,
        },
    }
    write_output(args.output.resolve(), [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
    print(json.dumps({key: {name: entry for name, entry in value.items() if name != "results"}
                      for key, value in report.items() if key in {"expansion", "routing"}},
                     ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
