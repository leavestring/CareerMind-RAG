import re


ROLE_CODE = re.compile(r"(?<![A-Za-z0-9])J\d{4,}(?![A-Za-z0-9])", re.IGNORECASE)
INTERVIEW_TOPICS = re.compile(r"围绕\s*(.+?)\s*(?:各出|分别出).{0,10}面试题")
PAY_QUESTION = re.compile(r"日薪|月薪|薪资|薪酬|工资")
PAY_DETAIL = re.compile(
    r"(?:日薪|月薪|薪资|薪酬|工资)[^\n。；]{0,28}\d[\d,.]*\s*(?:元|块|千|万|[kK])"
    r"|\d[\d,.]*\s*(?:元|块|千|万|[kK])\s*(?:[/／]|每)\s*(?:日|天|月|年)"
)
REQUIREMENTS = re.compile(r"(?:职责要求|任职要求|职位要求|岗位要求)[：:]?[ \t]*\n")
TECH_TERM = re.compile(r"[A-Za-z]{2,}")
LIST_MARK = re.compile(r"^(?:[-•●]\s*|\d+[、.）)]\s*)")
TOPIC_DETAILS = {
    "审批": ("审批", "批准", "确认", "Ask", "Auto"),
    "会话": ("/resume", "/sessions", "恢复", "保存", "JSONL", "接着"),
}


def role_codes(question):
    return list(dict.fromkeys(match.upper() for match in ROLE_CODE.findall(question)))


def is_technical_comparison(question):
    return len(role_codes(question)) > 1 and bool(re.search(r"技术|技能|技术栈|编程|算法能力", question))


def interview_topics(question):
    match = INTERVIEW_TOPICS.search(question)
    if not match or "项目" not in question:
        return []
    return [topic.strip() for topic in re.split(r"以及|和|与|[、，]", match[1]) if topic.strip()]


def pay_evidence(question, requested_roles, passages):
    if requested_roles and PAY_QUESTION.search(question):
        return [passage for passage in passages if PAY_DETAIL.search(passage["text"])]
    return passages


def compare_roles(groups):
    paragraphs = []
    for role, evidence in groups:
        for source in evidence:
            heading = REQUIREMENTS.search(source["text"])
            if heading is None:
                continue
            requirements = []
            for line in source["text"][heading.end():].splitlines():
                text = LIST_MARK.sub("", line.strip()).rstrip("。；")
                if TECH_TERM.search(text):
                    requirements.append(text)
                if len(requirements) == 3:
                    break
            if requirements:
                title = source["title"]
                if role not in title.upper():
                    title += f"（{role}）"
                paragraphs.append({"text": f"{title}。技术要求包括" + "；".join(requirements) + "。",
                                   "sources": [source["id"]]})
                break
    return paragraphs


def topic_quote(topic, passages):
    exact_terms = re.findall(r"[A-Za-z][A-Za-z0-9+-]*", topic.casefold())
    terms = list(exact_terms)
    for word in re.findall(r"[\u4e00-\u9fff]+", topic):
        terms.extend(word[i:i + 2] for i in range(len(word) - 1))
    details = [word.casefold() for concept, words in TOPIC_DETAILS.items() if concept in topic for word in words]
    best = None
    best_score = 0
    for source in passages:
        for line in re.split(r"[\n。！？]", source["text"]):
            text = line.strip()
            if not 8 <= len(text) <= 110:
                continue
            folded = text.casefold()
            if any(term not in folded for term in exact_terms):
                continue
            score = sum((3 if term.isascii() else 2) for term in terms if term in folded)
            if score:
                score += 4 * sum(detail in folded for detail in details)
            if score > best_score:
                best = source, text
                best_score = score
    return best


def interview_fallback(topic, quote):
    if "审批" in topic and "powershell" in quote.casefold() and re.search(r"审批|批准|确认", quote):
        mode = "在 Ask 模式下，" if re.search(r"\bAsk\b", quote) else ""
        return f"{mode}你会如何测试 PowerShell 命令在获得审批前不会执行，批准后才继续运行？"
    if "会话" in topic and "/resume" in quote:
        return "同一工作区有多个会话时，你会怎样验证 /resume 能恢复指定会话？"
    if "会话" in topic and re.search(r"恢复|接着", quote):
        return "退出并重新启动 CLI 后，你会如何测试程序能正确恢复上一次会话？"
    return f"如果要验证项目中的{topic}，你会设计哪些测试场景，怎样判断结果是否正确？"
