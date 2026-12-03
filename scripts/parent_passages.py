import json
import re

from split_documents import BOUNDARIES, PROSE_ORDER


PARENT_MAX_CHARS = 1500
PARENT_CATEGORIES = {"面试题与面经", "面试经验", "实习经验", "个人项目资料"}
JOB_FIELDS = (
    re.compile(r"每周|到岗|出勤|工作日"),
    re.compile(r"实习(?:多久|时长|周期|几个月)|个月"),
    re.compile(r"毕业|届"),
    re.compile(r"学历|专业|学位|本科|大专|硕士|博士"),
    re.compile(r"证书|资质|证照|优先条件"),
    re.compile(r"城市|地点|在哪"),
    re.compile(r"职责|做什么|工作内容|技能|技术要求|技术栈"),
    re.compile(r"薪资|工资|日薪|月薪|待遇"),
)


def load_parent_documents(data_dir):
    path = data_dir / "processed" / "documents.jsonl"
    try:
        with path.open(encoding="utf-8-sig") as records:
            documents = (json.loads(line) for line in records if line.strip())
            return {document["id"]: document["text"] for document in documents}
    except FileNotFoundError:
        return {}


def parent_span(document, child_start, child_end, budget):
    extra = budget - (child_end - child_start)
    left = max(0, child_start - extra // 2)
    right = min(len(document), left + budget)
    left = max(0, right - budget)

    if left:
        for kind in PROSE_ORDER:
            boundary = BOUNDARIES[kind].search(document, left, child_start)
            if boundary:
                left = boundary.end()
                break
    if right < len(document):
        for kind in PROSE_ORDER:
            boundaries = list(BOUNDARIES[kind].finditer(document, child_end, right))
            if boundaries:
                right = boundaries[-1].end()
                break
    return left, right


def expand_evidence_groups(groups, question, data_dir, evidence_budget):
    categories = PARENT_CATEGORIES
    if sum(bool(pattern.search(question)) for pattern in JOB_FIELDS) > 1:
        categories = categories | {"招聘JD"}
    if not any(item["category"] in categories for _, passages in groups for item in passages):
        return groups

    documents = load_parent_documents(data_dir)
    for _, passages in groups:
        remaining = evidence_budget - sum(len(item["text"]) for item in passages)
        seen = {item["text"] for item in passages}
        for item in passages:
            if item["category"] not in categories or remaining <= 0:
                continue
            document = documents.get(item["document_id"])
            start, end = item["char_start"], item["char_end"]
            if (document is None or not isinstance(start, int) or not isinstance(end, int)
                    or not 0 <= start < end <= len(document) or document[start:end].strip() != item["text"]):
                continue
            budget = min(PARENT_MAX_CHARS, len(item["text"]) + remaining)
            if budget <= end - start:
                continue
            left, right = parent_span(document, start, end, budget)
            window = document[left:right]
            parent = window.strip()
            added = len(parent) - len(item["text"])
            if added <= 0 or parent in seen:
                continue
            seen.add(parent)
            remaining -= added
            item.update(
                text=parent, child_char_start=start, child_char_end=end,
                char_start=left + len(window) - len(window.lstrip()),
                char_end=left + len(window.rstrip()),
            )
    return groups
