import argparse
import json
from contextlib import closing
from pathlib import Path

from qdrant_client import QdrantClient, models

from embeddings import MAX_TOKENS, MODEL, MODEL_FILE, REVISION, E5Encoder, get_model_file, load_tokenizer
from recall_channels import expand_query, keyword_candidates, reciprocal_rank_fusion
from reranker import BGEReranker, REVISION as RERANKER_REVISION


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CANDIDATES = 20
DEFAULT_TOP_K = 5
BGE_WEIGHT = 0.55


def load_search_index(data_dir, model_dir, threads):
    report_path = data_dir / "processed" / "embedding_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    if (report["model"], report["model_revision"], report["model_file"]) != (MODEL, REVISION, MODEL_FILE):
        raise ValueError("The stored collection was built with a different embedding model")
    cache = model_dir / "multilingual-e5-small" / REVISION
    encoder = E5Encoder(load_tokenizer(cache), get_model_file(cache, MODEL_FILE), threads)
    database = report["database"]
    return encoder, data_dir / database["path"], database["collection"]


def load_reranker(model_dir, threads, batch_size):
    return BGEReranker(model_dir / "bge-reranker-base" / RERANKER_REVISION, threads, batch_size)


def candidate_filter(category, job_code, source_ids):
    conditions = []
    if category:
        conditions.append(models.FieldCondition(key="metadata.category", match=models.MatchValue(value=category)))
    if job_code:
        conditions.append(models.FieldCondition(key="metadata.title", match=models.MatchText(text=job_code)))
    if source_ids is not None:
        conditions.append(models.FieldCondition(key="source_id", match=models.MatchAny(any=list(source_ids))))
    return models.Filter(must=conditions) if conditions else None


def dense_candidates(db, collection, vector, query_filter, limit):
    points = db.query_points(collection, query=vector, query_filter=query_filter, limit=limit, with_payload=True).points
    return [
        {
            "point_id": str(point.id),
            "dense_score": point.score,
            "dense_rank": rank,
            **point.payload,
        }
        for rank, point in enumerate(points, 1)
    ]


def retrieve_candidates(db, collection, encoder, query, limit, category=None, job_code=None, source_ids=None):
    if source_ids is not None and not source_ids:
        return []
    query_filter = candidate_filter(category, job_code, source_ids)
    vector = encoder.encode([query], kind="query")[0].tolist()
    return dense_candidates(db, collection, vector, query_filter, limit)


def retrieve_multichannel(db, collection, encoder, query, limit, category=None, job_code=None, source_ids=None):
    if source_ids is not None and not source_ids:
        return []
    query_filter = candidate_filter(category, job_code, source_ids)
    expanded = expand_query(query)
    if expanded and len(encoder.tokenizer.encode(f"query: {expanded}").ids) > MAX_TOKENS:
        expanded = None
    queries = [query, expanded] if expanded else [query]
    vectors = encoder.encode(queries, kind="query").tolist()
    channels = {
        "dense": dense_candidates(db, collection, vectors[0], query_filter, limit),
        "keyword": keyword_candidates(db, collection, query, query_filter, limit),
    }
    if expanded:
        channels["expanded_dense"] = dense_candidates(db, collection, vectors[1], query_filter, limit)
    return reciprocal_rank_fusion(channels, limit)


def candidate_rank(candidate):
    return candidate["recall_rank"] if "recall_rank" in candidate else candidate["dense_rank"]


def rerank_candidates(reranker, query, candidates):
    scores = reranker.score(query, [candidate["text"] for candidate in candidates])
    ranked = [
        {**candidate, "rerank_score": score}
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    return sorted(ranked, key=lambda candidate: (-candidate["rerank_score"], candidate_rank(candidate)))


def normalized_scores(candidates, key):
    values = [candidate[key] for candidate in candidates]
    if not values:
        return []
    lower, upper = min(values), max(values)
    if lower == upper:
        return [0.0] * len(values)
    return [(value - lower) / (upper - lower) for value in values]


def fuse_candidates(ranked):
    key = "rrf_score" if ranked and "rrf_score" in ranked[0] else "dense_score"
    retrieval = normalized_scores(ranked, key)
    bge = normalized_scores(ranked, "rerank_score")
    fused = [
        {**candidate, "fusion_score": (1 - BGE_WEIGHT) * similarity + BGE_WEIGHT * relevance}
        for candidate, similarity, relevance in zip(ranked, retrieval, bge, strict=True)
    ]
    return sorted(fused, key=lambda candidate: (-candidate["fusion_score"], candidate_rank(candidate)))


def main():
    parser = argparse.ArgumentParser(description="Retrieve CareerMind evidence with optional local reranking.")
    parser.add_argument("query")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K)
    parser.add_argument("--candidates", type=int, default=DEFAULT_CANDIDATES)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--category", help="Restrict candidates to one indexed source category.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--no-rerank", action="store_true", help="Use multi-channel RRF order without BGE.")
    mode.add_argument("--bge-only", action="store_true", help="Use BGE scores alone for the ranking.")
    mode.add_argument("--compare", action="store_true", help="Compare pure dense retrieval, RRF recall, BGE-only and final results.")
    args = parser.parse_args()
    query = args.query.strip()
    if not query or not 1 <= args.top_k <= args.candidates or min(args.threads, args.batch_size) < 1:
        parser.error("expected a query, 1 <= top-k <= candidates, and positive threads and batch size")

    encoder, store, collection = load_search_index(args.data_dir.resolve(), args.model_dir.resolve(), args.threads)
    with closing(QdrantClient(path=str(store))) as db:
        candidates = retrieve_multichannel(db, collection, encoder, query, args.candidates, args.category)
        if args.compare:
            dense = retrieve_candidates(db, collection, encoder, query, args.top_k, args.category)
    response = {"query": query, "collection": collection, "candidate_count": len(candidates)}
    if args.no_rerank:
        response["ranking"] = "rrf"
        response["results"] = candidates[:args.top_k]
    else:
        ranked = candidates
        if candidates:
            reranker = load_reranker(args.model_dir.resolve(), args.threads, args.batch_size)
            ranked = rerank_candidates(reranker, query, candidates)
        if args.compare:
            response["dense_results"] = dense
            response["rrf_results"] = candidates[:args.top_k]
            response["bge_results"] = ranked[:args.top_k]
        response["ranking"] = "bge" if args.bge_only else "fusion"
        response["results"] = (ranked if args.bge_only else fuse_candidates(ranked))[:args.top_k]
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
