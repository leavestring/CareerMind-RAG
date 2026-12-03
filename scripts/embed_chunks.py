import argparse
import hashlib
import json
from contextlib import closing
from pathlib import Path
from statistics import median
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient, models

from embeddings import (
    DIMENSIONS, HF_ENDPOINT, MAX_TOKENS, MODEL, MODEL_FILE, REVISION, E5Encoder, get_model_file, load_tokenizer,
)
from pipeline_io import write_output
from split_documents import BOUNDARIES, CODE_ORDER, PROSE_ORDER, choose_end


ROOT = Path(__file__).resolve().parents[1]
PASSAGE_PREFIX = "passage: "


def fit_chunk(chunk, tokenizer):
    text = chunk["text"]
    order = CODE_ORDER if chunk["metadata"].get("cell_type") == "code" else PROSE_ORDER
    start = 0
    while start < len(text):
        remainder = text[start:]
        encoded = tokenizer.encode(PASSAGE_PREFIX + remainder)
        if len(encoded.ids) <= MAX_TOKENS:
            yield start, len(text), len(encoded.ids)
            return

        token_end = encoded.offsets[MAX_TOKENS - 2][1] - len(PASSAGE_PREFIX)
        upper = min(len(remainder) - 1, max(1, token_end))
        boundaries = {kind: [match.end() for match in BOUNDARIES[kind].finditer(remainder)] for kind in order}
        size, _ = choose_end(boundaries, max(1, upper * 3 // 4), upper, upper)
        count = len(tokenizer.encode(PASSAGE_PREFIX + remainder[:size]).ids)
        while count > MAX_TOKENS and size > 1:
            size -= 1
            count = len(tokenizer.encode(PASSAGE_PREFIX + remainder[:size]).ids)
        if count > MAX_TOKENS:
            raise ValueError(f"Cannot fit chunk {chunk['id']} within the model token limit")
        yield start, start + size, count
        start += size


def prepare_records(chunks, tokenizer, collection):
    for chunk in chunks:
        metadata = chunk["metadata"]
        for part, (start, end, tokens) in enumerate(fit_chunk(chunk, tokenizer), 1):
            point_id = str(uuid5(NAMESPACE_URL, f"{collection}:{chunk['id']}:{start}-{end}"))
            yield point_id, {
                "chunk_id": chunk["id"],
                "document_id": chunk["document_id"],
                "source_id": chunk["source_id"],
                "text": chunk["text"][start:end],
                "metadata": {
                    **metadata,
                    "char_start": metadata["char_start"] + start,
                    "char_end": metadata["char_start"] + end,
                    "overlap_chars": max(0, min(end, metadata["overlap_chars"]) - start),
                    "embedding_part": part,
                    "embedding_tokens": tokens,
                },
            }


def ensure_collection(db, name):
    if not db.collection_exists(name):
        db.create_collection(name, vectors_config=models.VectorParams(size=DIMENSIONS, distance=models.Distance.COSINE))
    vector_params = db.get_collection(name).config.params.vectors
    if not isinstance(vector_params, models.VectorParams) or (
        vector_params.size != DIMENSIONS or vector_params.distance != models.Distance.COSINE
    ):
        raise ValueError(f"Unexpected vector schema for {name}")


def write_vectors(db, collection, records, tokenizer, cache, batch_size, threads, model_endpoint):
    ensure_collection(db, collection)
    encoder = None
    encoded_points = 0
    for offset in range(0, len(records), batch_size):
        batch = records[offset:offset + batch_size]
        existing = db.retrieve(collection, [point_id for point_id, _ in batch], with_payload=False, with_vectors=False)
        stored_ids = {str(point.id) for point in existing}
        missing = [(point_id, payload) for point_id, payload in batch if point_id not in stored_ids]
        if missing:
            if encoder is None:
                encoder = E5Encoder(tokenizer, get_model_file(cache, MODEL_FILE, model_endpoint), threads)
            vectors = encoder.encode([payload["text"] for _, payload in missing])
            points = [
                models.PointStruct(id=point_id, vector=vector.tolist(), payload=payload)
                for (point_id, payload), vector in zip(missing, vectors, strict=True)
            ]
            db.upsert(collection, points, wait=True)
            encoded_points += len(points)
        processed = min(offset + batch_size, len(records))
        if processed == len(records) or processed % (batch_size * 10) == 0:
            print(f"Checked {processed}/{len(records)} points, embedded {encoded_points} this run.", flush=True)

    count = db.count(collection, exact=True).count
    if count != len(records):
        raise RuntimeError(f"Expected {len(records)} points but found {count} in {collection}")
    return count


def run(data_dir, cache, batch_size, threads, model_endpoint, *, store_path=None):
    source_path = data_dir / "processed" / "chunks.jsonl"
    raw_bytes = source_path.read_bytes()
    source_sha = hashlib.sha256(raw_bytes).hexdigest()
    chunks = [json.loads(line) for line in raw_bytes.decode("utf-8-sig").split("\n") if line.strip()]
    if not chunks or len({row["id"] for row in chunks}) != len(chunks):
        raise ValueError("Expected non-empty chunk input with unique chunk IDs")
    if any(not row["text"].strip() for row in chunks):
        raise ValueError("Chunk input contains empty text")

    tokenizer = load_tokenizer(cache, model_endpoint)
    generation_key = f"{source_sha}:{MODEL}:{REVISION}:{MODEL_FILE}:passage-token-split-v1"
    generation = hashlib.sha256(generation_key.encode()).hexdigest()[:20]
    collection = f"careermind_e5_small_{generation}"
    records = list(prepare_records(chunks, tokenizer, collection))
    token_lengths = [payload["metadata"]["embedding_tokens"] for _, payload in records]
    split_chunks = len({payload["chunk_id"] for _, payload in records if payload["metadata"]["embedding_part"] > 1})
    print(f"Prepared {len(records)} passages from {len(chunks)} chunks; {split_chunks} exceed the model limit.", flush=True)

    store_path = store_path or data_dir / "vector_store"
    with closing(QdrantClient(path=str(store_path))) as db:
        count = write_vectors(db, collection, records, tokenizer, cache, batch_size, threads, model_endpoint)
    with closing(QdrantClient(path=str(store_path))) as db:
        if db.count(collection, exact=True).count != count:
            raise RuntimeError("Persisted collection count differs after reopening")

    report = {
        "model": MODEL,
        "model_revision": REVISION,
        "model_file": MODEL_FILE,
        "inference_provider": "CPUExecutionProvider",
        "source_sha256": source_sha,
        "input_chunks": len(chunks),
        "input_sources": len({chunk["source_id"] for chunk in chunks}),
        "chunks_split_to_fit_model": split_chunks,
        "tokens_per_passage": {"median": median(token_lengths), "max": max(token_lengths), "limit": MAX_TOKENS},
        "database": {"path": "vector_store", "collection": collection, "points": count,
                     "dimensions": DIMENSIONS, "distance": "cosine"},
    }
    report_path = data_dir / "processed" / "embedding_report.json"
    write_output(report_path, [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
    print(f"Reopened {collection}: {count} persisted {DIMENSIONS}-dimensional vectors.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Embed CareerMind chunks into a persistent local Qdrant collection.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models" / "multilingual-e5-small" / REVISION)
    parser.add_argument("--model-endpoint", default=HF_ENDPOINT, help="Download origin for the checksum-pinned model files.")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("expected a positive batch size and thread count")
    run(args.data_dir.resolve(), args.model_dir.resolve(), args.batch_size, args.threads, args.model_endpoint)
