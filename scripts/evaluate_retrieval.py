import argparse
import json
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from qdrant_client import QdrantClient

from pipeline_io import write_output
from reranker import MODEL, REVISION
from search_documents import (
    BGE_WEIGHT, DEFAULT_CANDIDATES, DEFAULT_TOP_K, fuse_candidates, load_reranker, load_search_index,
    rerank_candidates, retrieve_candidates, retrieve_multichannel,
)


ROOT = Path(__file__).resolve().parents[1]
MODES = ("dense", "rrf", "bge", "fusion")


def normalize(text):
    return " ".join(text.casefold().split())


def relevant(result, evidence):
    metadata = result["metadata"]
    filename = Path(metadata["source_path"]).name
    text = normalize(result["text"])
    return any(
        rule["file"] == filename
        and ("page" not in rule or rule["page"] == metadata["page"])
        and all(normalize(term) in text for term in rule["terms"])
        for rule in evidence
    )


def summarize(results, evidence, top_k):
    highest = results[:top_k]
    hits = [rank for rank, item in enumerate(highest, 1) if relevant(item, evidence)]
    return {
        "first_relevant_rank": hits[0] if hits else None,
        "reciprocal_rank": 1 / hits[0] if hits else 0,
        "relevant_in_top_k": len(hits),
        "results": [
            {
                "source_path": item["metadata"]["source_path"],
                "page": item["metadata"]["page"],
                "char_start": item["metadata"]["char_start"],
                "dense_rank": item.get("dense_rank"),
                "channel_ranks": item.get("channel_ranks"),
                "relevant": rank in hits,
            }
            for rank, item in enumerate(highest, 1)
        ],
    }


def summarize_metrics(comparisons):
    metrics = {}
    for mode in MODES:
        results = [item[mode] for item in comparisons]
        metrics[mode] = {
            "hit_at_k": round(mean(float(item["first_relevant_rank"] is not None) for item in results), 3),
            "mrr_at_k": round(mean(item["reciprocal_rank"] for item in results), 3),
            "mean_relevant_in_top_k": round(mean(item["relevant_in_top_k"] for item in results), 3),
        }
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Compare ranking on CareerMind's manually specified evidence examples.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--output", type=Path, help="Override the retrieval report destination.")
    args = parser.parse_args()
    if min(args.threads, args.batch_size) < 1:
        parser.error("expected positive threads and batch size")

    cases = json.loads((args.data_dir / "retrieval_eval.json").read_text(encoding="utf-8"))
    if not cases or any(not case["evidence"] for case in cases):
        raise ValueError("Expected evaluation queries and evidence rules")
    encoder, store, collection = load_search_index(args.data_dir, args.model_dir, args.threads)
    reranker = load_reranker(args.model_dir, args.threads, args.batch_size)
    comparisons = []
    with closing(QdrantClient(path=str(store.resolve()))) as db:
        for case in cases:
            query, evidence = case["query"], case["evidence"]
            started = perf_counter()
            dense = retrieve_candidates(db, collection, encoder, query, DEFAULT_CANDIDATES)
            dense_done = perf_counter()
            candidates = retrieve_multichannel(db, collection, encoder, query, DEFAULT_CANDIDATES)
            retrieved = perf_counter()
            ranked = rerank_candidates(reranker, query, candidates)
            fused = fuse_candidates(ranked)
            done = perf_counter()
            results = {
                mode: summarize(items, evidence, DEFAULT_TOP_K)
                for mode, items in zip(MODES, (dense, candidates, ranked, fused), strict=True)
            }
            comparisons.append({
                "query": query,
                "split": case.get("split", "development"),
                "has_relevant_candidate": any(relevant(candidate, evidence) for candidate in candidates),
                **results,
                "dense_has_relevant_candidate": any(relevant(candidate, evidence) for candidate in dense),
                "dense_ms": round((dense_done - started) * 1000, 1),
                "multichannel_ms": round((retrieved - dense_done) * 1000, 1),
                "rerank_ms": round((done - retrieved) * 1000, 1),
            })
            ranks = ", ".join(f"{mode}: {results[mode]['first_relevant_rank']}" for mode in MODES)
            print(f"{query} | {ranks}", flush=True)

    report = {
        "collection": collection,
        "reranker": MODEL,
        "model_revision": REVISION,
        "candidate_count": DEFAULT_CANDIDATES,
        "top_k": DEFAULT_TOP_K,
        "query_count": len(comparisons),
        "queries_with_relevant_candidate": sum(item["has_relevant_candidate"] for item in comparisons),
        "dense_queries_with_relevant_candidate": sum(item["dense_has_relevant_candidate"] for item in comparisons),
        "fusion_bge_weight": BGE_WEIGHT,
        "metrics": summarize_metrics(comparisons),
        "metrics_by_split": {
            split: summarize_metrics([item for item in comparisons if item["split"] == split])
            for split in sorted({item["split"] for item in comparisons})
        },
        "median_dense_ms": round(median(item["dense_ms"] for item in comparisons), 1),
        "median_multichannel_ms": round(median(item["multichannel_ms"] for item in comparisons), 1),
        "median_added_rerank_ms": round(median(item["rerank_ms"] for item in comparisons), 1),
        "queries": comparisons,
    }
    target = args.output or args.data_dir / "processed" / "reranking_report.json"
    write_output(target, [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
    print(json.dumps({key: value for key, value in report.items() if key != "queries"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
