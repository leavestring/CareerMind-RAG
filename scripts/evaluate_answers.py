import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from pipeline_io import write_output


ROOT = Path(__file__).resolve().parents[1]


def load_documents(data_dir):
    path = data_dir / "processed" / "documents.jsonl"
    with path.open(encoding="utf-8") as source:
        documents = [json.loads(line) for line in source if line.strip()]
    return {
        (record["metadata"]["source_path"], record["metadata"]["page"], record["metadata"]["cell"]): record
        for record in documents
    }


def resolve_citations(result, documents, data_dir):
    evidence = {}
    for source in result["sources"]:
        path = Path(source["path"]).relative_to(data_dir).as_posix()
        document = documents.get((path, source["page"], source["cell"]))
        if not document or source["id"] in evidence:
            raise ValueError(f"找不到引用或引用重复 {source['id']}")
        metadata = document["metadata"]
        start, end = source["char_start"], source["char_end"]
        if (not 0 <= start < end <= len(document["text"])
                or source["url"] != (metadata.get("original_url") or metadata["source_url"])
                or source.get("collected_on") != metadata.get("collected_on")):
            raise ValueError(f"引用范围、链接或采集日期无效 {source['id']}")
        evidence[source["id"]] = {**source, "path": path, "text": document["text"][start:end].strip()}
    used = {item for paragraph in result["answer"] for item in paragraph["sources"]}
    if used != evidence.keys() or any(not paragraph["sources"] for paragraph in result["answer"]):
        raise ValueError("答案中的引用与出处清单不一致")
    return evidence


def matches(text, patterns):
    return all(re.search(pattern, text, re.IGNORECASE | re.DOTALL) for pattern in patterns)


def matches_check(paragraph, rule, evidence):
    body = paragraph["text"]
    if not matches(body, rule["answer"]) or rule.get("exclude") and matches(body, [rule["exclude"]]):
        return False
    if rule.get("check_basis"):
        quote = re.search(r"出题依据：「([^」]+)」", body)
        if quote is None or not matches(quote[1], rule["evidence"]):
            return False
    return any(evidence[ref]["path"] == rule["path"] and matches(evidence[ref]["text"], rule["evidence"])
               for ref in paragraph["sources"])


def check_answer(case, result, evidence):
    if case.get("expect_insufficient"):
        return {"明确资料不足且没有给出无证据回答": (
            result["insufficient_evidence"] and not result["answer"] and not evidence
        )}
    checks = {"返回有出处的回答": bool(result["answer"] and evidence and not result["insufficient_evidence"])}
    if "snapshot_date" in case:
        checks["岗位引用包含原文链接、采集日期和匹配状态"] = bool(evidence) and all(
            item["url"] and item["collected_on"] == case["snapshot_date"] and item["match_status"]
            for item in evidence.values() if item["category"] == "招聘JD"
        ) and any(item["category"] == "招聘JD" for item in evidence.values())
    if "forbidden_paths" in case:
        checks["未引用条件冲突的 JD"] = not any(
            item["path"] in case["forbidden_paths"] for item in evidence.values()
        )
    for rule in case["checks"]:
        checks[rule["name"]] = any(matches_check(paragraph, rule, evidence) for paragraph in result["answer"])
    if "min_question_count" in case:
        count = sum(len(re.findall(r"[？?]", paragraph["text"])) for paragraph in result["answer"])
        checks["实际输出了两道问句"] = count >= case["min_question_count"]
        checks["每道题的出题依据都能在对应引用中逐字找到"] = bool(result["answer"]) and all(
            (quote := re.search(r"出题依据：「([^」]+)」", paragraph["text"]))
            and any(quote[1] in evidence[ref]["text"] for ref in paragraph["sources"])
            for paragraph in result["answer"]
        )
    if case.get("verbatim_requirements"):
        checks["每个岗位列出的技术条款都能在对应 JD 中逐字找到"] = bool(result["answer"]) and all(
            len(parts := paragraph["text"].split("技术要求包括", 1)) == 2
            and all(any(requirement in evidence[ref]["text"] for ref in paragraph["sources"])
                    for requirement in parts[1].rstrip("。").split("；"))
            for paragraph in result["answer"]
        )
    return checks


def run_case(case, documents, data_dir, model_dir):
    started = perf_counter()
    command = [
        sys.executable, "-X", "utf8", str(ROOT / "scripts" / "ask.py"), case["question"], "--json",
        "--data-dir", str(data_dir), "--model-dir", str(model_dir),
    ]
    summary = {"id": case["id"], "question": case["question"]}
    try:
        process = subprocess.run(command, capture_output=True, encoding="utf-8", timeout=240)
        if process.returncode:
            raise RuntimeError(process.stderr.strip() or f"CLI exit code {process.returncode}")
        result = json.loads(process.stdout)
        evidence = resolve_citations(result, documents, data_dir)
        checks = check_answer(case, result, evidence)
        summary.update(
            passed=all(checks.values()),
            checks=checks,
            answer_mode=result["answer_mode"],
            insufficient_evidence=result["insufficient_evidence"],
            answer=result["answer"],
            sources=[{key: value for key, value in source.items() if key != "text"} for source in evidence.values()],
        )
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.TimeoutExpired) as error:
        summary.update(passed=False, error=str(error))
    summary["seconds"] = round(perf_counter() - started, 2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate actual CareerMind CLI answers and their cited passages.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "models")
    parser.add_argument("--case", action="append", help="Run only these case IDs without replacing the full report.")
    args = parser.parse_args()
    data_dir, model_dir = args.data_dir.resolve(), args.model_dir.resolve()
    cases = json.loads((data_dir / "answer_eval_cases.json").read_text(encoding="utf-8"))
    if args.case and not set(args.case) <= {case["id"] for case in cases}:
        parser.error("unknown case ID")
    documents = load_documents(data_dir)
    results = []
    for case in cases:
        if args.case and case["id"] not in args.case:
            continue
        result = run_case(case, documents, data_dir, model_dir)
        results.append(result)
        marker = "PASS" if result["passed"] else "FAIL"
        print(f"{marker} {result['id']} ({result['seconds']:.1f}s)", flush=True)
        if args.case:
            print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    report = {"total": len(results), "passed": sum(result["passed"] for result in results), "results": results}
    if not args.case:
        output = data_dir / "processed" / "answer_evaluation.json"
        write_output(output, [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
        print(output)
    print(f"{report['passed']}/{report['total']} passed")
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
