import re
from collections import Counter
from math import log1p
from unicodedata import normalize


TOKEN = re.compile(r"[\u3400-\u9fff]+|[a-z0-9]+(?:[+.#_-][a-z0-9]+)*")
INTERNSHIP_SEARCH = re.compile(
    r"(?:怎么(?:样)?|如何|怎样)(?:才能|能|快速|尽快|高效|更快|更容易)*(?:找到|获得|拿到|找|申请)"
    r"(?:一份|一个)?实习(?:机会|岗位)?[？?。！!]*"
)
EXPANSIONS = (
    (INTERNSHIP_SEARCH, "求职复盘 简历 项目 岗位投递 面试准备"),
    (re.compile(r"到岗|出勤|实习(?:多久|时长|几个月)"), "每周工作日 实习周期 出勤要求"),
    (re.compile(r"校招|应届"), "校园招聘 应届毕业生"),
    (re.compile(r"简历(?:样例|示例|范例|模板)"), "教育背景 项目经历 求职简历"),
    (re.compile(r"\bReAct\b", re.I), "Reasoning and Acting thought action observation"),
    (re.compile(r"\bRAG\b", re.I), "检索增强生成 retrieval augmented generation"),
    (re.compile(r"\bbad case\b|回归|退化", re.I), "回归测试 regression testing 评测集"),
    (re.compile(r"记忆|\bmemory\b", re.I), "短期记忆 长期记忆 agent memory"),
)


def expand_query(query):
    hints = [terms for pattern, terms in EXPANSIONS if pattern.search(query)]
    return f"{query} {' '.join(hints)}" if hints else None


def tokenize(text):
    for term in TOKEN.findall(normalize("NFKC", text).casefold()):
        if term[0].isascii() or len(term) == 1:
            yield term
        else:
            yield from (term[index:index + 2] for index in range(len(term) - 1))


def keyword_candidates(db, collection, query, query_filter, limit):
    terms = set(tokenize(query))
    if not terms:
        return []
    offset = None
    documents = []
    frequency = Counter()
    total_length = 0
    document_count = 0
    while True:
        points, offset = db.scroll(collection, scroll_filter=query_filter, offset=offset, limit=128,
                                   with_payload=True, with_vectors=False)
        for point in points:
            payload = point.payload
            tokens = Counter(tokenize(payload["metadata"]["title"] + "\n" + payload["text"]))
            length = tokens.total()
            if not length:
                continue
            document_count += 1
            total_length += length
            matches = {term: tokens[term] for term in sorted(terms & tokens.keys())}
            if matches:
                frequency.update(matches.keys())
                documents.append((point, length, matches))
        if offset is None:
            break
    if not documents:
        return []

    average_length = total_length / document_count
    idf = {term: log1p((document_count - count + 0.5) / (count + 0.5))
           for term, count in frequency.items()}
    scored = []
    for point, length, matches in documents:
        normalization = 1.2 * (0.25 + 0.75 * length / average_length)
        score = sum(idf[term] * count * 2.2 / (count + normalization) for term, count in matches.items())
        scored.append((score, str(point.id), point.payload))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [{"point_id": point_id, **payload} for _, point_id, payload in scored[:limit]]


def reciprocal_rank_fusion(channels, limit):
    merged = {}
    for channel, candidates in channels.items():
        for rank, candidate in enumerate(candidates, 1):
            point_id = candidate["point_id"]
            item = merged.setdefault(point_id, {**candidate, "rrf_score": 0.0, "channel_ranks": {}})
            if channel in item["channel_ranks"]:
                continue
            item["channel_ranks"][channel] = rank
            item["rrf_score"] += 1 / (60 + rank)
    ordered = sorted(merged.values(), key=lambda item: (
        -item["rrf_score"], item["channel_ranks"].get("dense", float("inf")), item["point_id"],
    ))
    return [{**item, "recall_rank": rank} for rank, item in enumerate(ordered[:limit], 1)]
