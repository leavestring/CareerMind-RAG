import argparse
import hashlib
import json
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from pathlib import Path
from statistics import median

from pipeline_io import write_output


ROOT = Path(__file__).resolve().parents[1]
BOUNDARIES = {
    "paragraph": re.compile(r"\n[ \t]*\n+"),
    "sentence": re.compile(r"""(?:[。！？]+[”’」』）】》"']*|[.!?]+[”’」』）】》"']*(?=\s|$))[ \t]*"""),
    "line": re.compile(r"\n"),
    "clause": re.compile(r"[；;，、][ \t]*|,[ \t]+"),
    "space": re.compile(r"[ \t]+"),
}
PROSE_ORDER = ("paragraph", "sentence", "line", "clause", "space")
CODE_ORDER = ("paragraph", "line", "space")


def choose_end(boundaries, lowest, target, highest):
    for kind, positions in boundaries.items():
        left = bisect_left(positions, lowest)
        right = bisect_right(positions, highest)
        if left < right:
            position = min(positions[left:right], key=lambda point: (abs(point - target), -point))
            return position, kind
    return target, "character"


def choose_start(boundaries, previous_start, end, overlap):
    if not overlap:
        return end
    earliest = max(previous_start + 1, end - overlap)
    latest = end - max(1, overlap // 3)
    for positions in boundaries.values():
        index = bisect_left(positions, earliest)
        if index < len(positions) and positions[index] <= latest:
            return positions[index]
    return earliest


def chunk_spans(text, order, target_size, max_size, overlap):
    boundaries = {
        kind: [match.end() for match in BOUNDARIES[kind].finditer(text)]
        for kind in order
    }
    start = 0
    minimum_size = max(target_size * 3 // 4, overlap + 1)
    minimum_tail = target_size // 4
    while len(text) - start > max_size:
        lowest = start + minimum_size
        highest = min(start + max_size, max(lowest, len(text) - minimum_tail))
        target = min(start + target_size, highest)
        end, kind = choose_end(boundaries, lowest, target, highest)
        yield start, end, kind
        start = choose_start(boundaries, start, end, overlap)
    if start < len(text):
        yield start, len(text), "document_end"


def split_document(document, *, target_size, max_size, overlap):
    text = document["text"]
    metadata = document["metadata"]
    order = CODE_ORDER if metadata.get("cell_type") == "code" else PROSE_ORDER
    previous_end = 0
    spans = chunk_spans(text, order, target_size, max_size, overlap)
    for index, (start, end, boundary) in enumerate(spans, 1):
        yield {
            "id": f"{document['id']}:chunk:{start}-{end}",
            "document_id": document["id"],
            "source_id": document["source_id"],
            "text": text[start:end],
            "metadata": {
                **metadata,
                "chunk_index": index,
                "char_start": start,
                "char_end": end,
                "overlap_chars": max(0, previous_end - start),
                "end_boundary": boundary,
            },
        }
        previous_end = end


def run(data_dir, target_size, max_size, overlap):
    directory = data_dir / "processed"
    source = directory / "documents.jsonl"
    input_bytes = source.read_bytes()
    document_ids = set()
    source_ids = set()
    chunks = []
    for line_number, line in enumerate(input_bytes.decode("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        document = json.loads(line)
        if not document["text"].strip():
            raise ValueError(f"第 {line_number} 行正文为空")
        if document["id"] in document_ids:
            raise ValueError(f"第 {line_number} 行文档 ID 重复")
        document_ids.add(document["id"])
        source_ids.add(document["source_id"])
        chunks.extend(split_document(document, target_size=target_size, max_size=max_size, overlap=overlap))
    if not chunks:
        raise ValueError(f"{source} 中没有可切分的记录")

    lengths = [len(chunk["text"]) for chunk in chunks]
    report = {
        "input": source.name,
        "input_sha256": hashlib.sha256(input_bytes).hexdigest(),
        "settings": {
            "target_chars": target_size,
            "max_chars": max_size,
            "max_overlap_chars": overlap,
            "prose_boundary_order": PROSE_ORDER,
            "code_cell_boundary_order": CODE_ORDER,
        },
        "source_count": len(source_ids),
        "document_count": len(document_ids),
        "chunk_count": len(chunks),
        "chunk_counts_by_format": dict(sorted(Counter(chunk["metadata"]["format"] for chunk in chunks).items())),
        "end_boundaries": dict(sorted(Counter(chunk["metadata"]["end_boundary"] for chunk in chunks).items())),
        "length_chars": {"min": min(lengths), "median": median(lengths), "max": max(lengths)},
    }
    write_output(directory / "chunks.jsonl", (json.dumps(chunk, ensure_ascii=False) + "\n" for chunk in chunks))
    write_output(directory / "chunk_report.json", [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
    print(f"Split {len(document_ids)} documents into {len(chunks)} chunks.")
    print(directory / "chunks.jsonl")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split cleaned CareerMind documents into overlapping text chunks.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--target-size", type=int, default=850, help="Preferred number of characters per chunk.")
    parser.add_argument("--max-size", type=int, default=1000, help="Maximum number of characters per chunk.")
    parser.add_argument("--overlap", type=int, default=120, help="Maximum overlap in characters.")
    args = parser.parse_args()
    if not 0 <= args.overlap < args.target_size <= args.max_size:
        parser.error("expected 0 <= overlap < target-size <= max-size")
    run(args.data_dir.resolve(), args.target_size, args.max_size, args.overlap)
