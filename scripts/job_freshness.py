"""Conservative live vacancy answers, separate from historical RAG evidence."""
import json
import re
from datetime import date, datetime, time, timedelta, timezone
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from bs4 import BeautifulSoup

from job_search import CITIES, FAMILIES, compatibility, parse_job_query

CHINA_TIME = timezone(timedelta(hours=8))
FRESHNESS = timedelta(days=7)
OPEN = {"open", "verified_open"}
CLOSED = {"closed", "verified_closed", "closed_at_capture", "expired", "inactive", "unpublished", "superseded"}
OFFICIAL_HOSTS = {
    "jobs.apple.com", "talent.hikvision.com", "talent.baidu.com", "careers.statestreet.com",
    "careers.microsoft.com", "jobs.careers.microsoft.com", "careers.tencent.com",
    "join.qq.com", "jobs.bytedance.com", "campus.bytedance.com", "careers.alibaba.com",
    "campus.alibaba.com", "career.huawei.com", "zhaopin.meituan.com",
}
DIRECT = re.compile(
    r"(?:还|仍|现在|目前|今天|现在还)(?:能|可以|可)投|(?:还|仍|目前|现在)(?:在)?招"
    r"|(?:还能|还可以|现在能|现在可以)(?:投递|报名|申请)|(?:投递|招聘|申请|报名)(?:状态|截止|结束|关闭)"
    r"|(?:这个岗位|这条|该岗位|此岗位).{0,12}(?:能投|在招|下架|关闭|过期|截止)"
    r"|(?:still\s+(?:accepting applications|open|hiring)|can\s+i\s+still\s+apply|application deadline)",
    re.IGNORECASE,
)
BROAD = re.compile(
    r"(?:现在|目前|当前|今天|近期).{0,24}(?:可投|能投|在招|开放|还招|有哪些|有啥)"
    r"|(?:有哪些|哪些|有什么|有啥|有没有).{0,22}(?:还能投|可投|在招|开放|正在招)"
    r"|(?:正在招|在招|可投)的.{0,30}(?:岗位|职位|实习|校招|工作)"
    r"|(?:open|active)\s+(?:internships|job postings|vacancies)|currently\s+(?:open|hiring)",
    re.IGNORECASE,
)
BROAD_SCOPE = re.compile(r"岗位|职位|实习|校招|工作|招聘|能投什么|可投|在招|job|role|vacan|intern", re.IGNORECASE)
HISTORICAL = re.compile(r"往年|以前|过去|历史|曾经|通常|一般", re.I)
AI_ROLE = re.compile(r"\bRAG\b|\bagent\b|智能体|AI\s*(?:应用|实习|intern)|\bNLP\b|大模型|检索增强", re.I)
PRONOUN = re.compile(r"(?:这条|这个岗位|这个职位|该岗位|该职位|此岗位|它还|this (?:job|posting|role))", re.I)
BAIDU_CODE = re.compile(r"(?<![A-Za-z0-9])J\d{4,}(?![A-Za-z0-9])", re.I)
APPLE_PATH = re.compile(r"/[a-z]{2}-[a-z]{2}/details/(\d{9}-\d{3,8})/[a-z0-9-]{1,160}/?")
APPLE_HYDRATION = "window.__staticRouterHydrationData = JSON.parse("
APPLE_CTA = re.compile(r"submit resume|apply now|开始申请|提交简历|立即申请", re.I)
APPLE_CLOSED = re.compile(r"(?:no longer (?:available|accepting applications)|this (?:job|position) has been filled|职位已下线|该职位已关闭|不再接受申请)", re.I)


def live_intent(question):
    # Strip URLs before classification; a URL may appear in a job-history question.
    question = re.sub(r"https?://[^\s，。！？]+", "", question)
    if HISTORICAL.search(question) and not re.search(r"现在|目前|当前|今天|还在招|还能投", question):
        return None
    if BROAD.search(question) and BROAD_SCOPE.search(question) and not PRONOUN.search(question):
        return "current"
    if DIRECT.search(question):
        return "single"
    return None


def parse_time(value, *, end_of_day=False):
    if not isinstance(value, str):
        return None
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            return datetime.combine(date.fromisoformat(value), time.max if end_of_day else time.min, CHINA_TIME)
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        return parsed if parsed.tzinfo is not None else None
    except ValueError:
        return None


def official_parts(url):
    if not isinstance(url, str) or len(url) > 2048 or re.search(r"[\x00-\x20\\]", url):
        return None
    try:
        parsed = urlsplit(url)
        if parsed.scheme != "https" or parsed.netloc not in OFFICIAL_HOSTS or not parsed.path.startswith("/"):
            return None
        return parsed
    except ValueError:
        return None


def snapshot_status(entry, now):
    if entry.get("posting_status") in CLOSED:
        return "closed"
    value = entry.get("application_deadline")
    deadline = parse_time(value, end_of_day=True)
    if deadline and now > deadline:
        return "closed"
    verified = parse_time(entry.get("last_verified_at"))
    if (entry.get("posting_status") in OPEN and (value in (None, "") or deadline is not None)
            and verified and timedelta() <= now - verified <= FRESHNESS
            and official_parts(entry.get("source_url"))):
        return "open"
    return "unverified"


def load_jobs(data_dir):
    path = data_dir / "sources.json"
    if not path.is_file():
        return []
    manifest = json.loads(path.read_text(encoding="utf-8"))
    return [
        entry for entry in manifest.get("entries", [])
        if entry.get("category") == "招聘JD" and entry.get("status") == "saved"
        and isinstance(entry.get("title"), str) and entry["title"].strip()
    ]


def normalize(value):
    return re.sub(r"[\W_]+", "", str(value)).casefold()


def explicit_matches(question, jobs):
    question_compact = normalize(question)
    hits = []
    for item in jobs:
        title = normalize(item["title"])
        url = official_parts(item.get("source_url"))
        apple = APPLE_PATH.fullmatch(url.path) if url and url.hostname == "jobs.apple.com" else None
        ids = [str(item.get("posting_id") or ""), str((item.get("job") or {}).get("code") or ""),
               *BAIDU_CODE.findall(item["title"])]
        if apple:
            ids.append(apple[1])
        if ((len(title) >= 5 and title in question_compact)
                or any(len(code) >= 5 and re.search(r"(?<![a-zA-Z0-9])" + re.escape(code)
                                                      + r"(?![a-zA-Z0-9])", question, re.I) for code in ids)
                or (url and item["source_url"] in question)):
            hits.append(item)
    return hits


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_apple(url):
    """Fetch only a prevalidated expected Apple route; no proxies or redirects."""
    urlinfo = official_parts(url)
    if not urlinfo or urlinfo.hostname != "jobs.apple.com" or not APPLE_PATH.fullmatch(urlinfo.path):
        return None
    target = urlunsplit(("https", "jobs.apple.com", urlinfo.path, "", ""))
    opener = build_opener(ProxyHandler({}), NoRedirect())
    try:
        with opener.open(Request(target, headers={"Accept": "text/html", "User-Agent": "CareerMind/0.1"}),
                         timeout=4) as response:
            if response.status != 200 or response.headers.get_content_type() != "text/html":
                return None
            payload = response.read(800_001)
            return payload if len(payload) <= 800_000 else None
    except (OSError, URLError, ValueError):
        return None


def verify_apple(entry, now, fetch=None):
    """Return a status and explanation; never treat an ordinary HTTP 200 as open."""
    url = entry.get("source_url")
    urlinfo = official_parts(url)
    match = APPLE_PATH.fullmatch(urlinfo.path) if urlinfo and urlinfo.hostname == "jobs.apple.com" else None
    if not match:
        return "unverified", "此来源尚未接入按需核验。"
    payload = (fetch or fetch_apple)(url)
    if not payload:
        return "unverified", "本次未读到岗位详情页，无法核验。"
    soup = BeautifulSoup(payload, "html.parser")
    try:
        script = next(tag.string for tag in soup.find_all("script") if APPLE_HYDRATION in (tag.string or ""))
        state = json.loads(json.JSONDecoder().raw_decode(script.split(APPLE_HYDRATION, 1)[1].lstrip())[0])
        job = state["loaderData"]["jobDetails"]["jobsData"]
        if job.get("jobNumber") != match[1] or not job.get("postingTitle"):
            raise ValueError("Job mismatch")
    except (StopIteration, KeyError, ValueError, TypeError, AttributeError):
        return "unverified", "页面未确认同一岗位编号，无法核验。"
    for tag in soup.select("script, style, template"):
        tag.decompose()
    if APPLE_CLOSED.search(soup.get_text(" ", strip=True)):
        return "closed", "原页面明确表示已不再开放。"
    location = job.get("selectedLocation")
    if isinstance(location, dict) and location.get("active") is False:
        return "closed", "原页面标记此岗位的招聘地点已停用。"
    deadline = parse_time(job.get("applicationDeadline") or job.get("validThrough"), end_of_day=True)
    if deadline and now > deadline:
        return "closed", "原页面标明的截止时间已过。"
    active_cta = any(
        APPLE_CTA.fullmatch(control.get_text(" ", strip=True))
        and not control.has_attr("disabled") and control.get("aria-disabled") != "true"
        and not control.find_parent(attrs={"hidden": True}) and not control.has_attr("hidden")
        for control in soup.select("main button, main a[href]")
    )
    if isinstance(location, dict) and location.get("active") is True and active_cta:
        return "open", "原页面的岗位编号、有效地点与投递入口均已核对。"
    return "unverified", "岗位详情可访问，但未确认有效投递入口。"


def label_historical_postings(result, data_dir, now=None):
    """Disclose availability separately from facts supported by the snapshot."""
    cited = [source for source in result["sources"] if source.get("category") == "招聘JD"]
    if not cited or result.get("insufficient_evidence"):
        return result
    now = now or datetime.now(timezone.utc)
    by_url = {entry.get("source_url"): entry for entry in load_jobs(data_dir) if entry.get("source_url")}
    unverified = []
    closed = []
    for source in cited:
        state = snapshot_status(by_url.get(source.get("url"), {}), now)
        source["posting_status"] = state
        if state == "unverified":
            unverified.append(source["id"])
        elif state == "closed":
            closed.append(source["id"])
    notices = []
    if unverified:
        notices.append({"text": "以上所引部分招聘资料是岗位快照，当前投递状态未核实；不能据此认为仍可投。",
                        "sources": unverified})
    if closed:
        notices.append({"text": "以上所引部分岗位已关闭或截止，仅可作为历史参考。",
                        "sources": closed})
    if notices:
        result["availability_notices"] = notices
    return result


def answer_live(question, data_dir, now=None, fetch=None):
    intent = live_intent(question)
    if not intent:
        return None
    now = now or datetime.now(timezone.utc)
    jobs = load_jobs(data_dir)
    paragraphs, sources, evidence = [], [], []

    def add(entry, state, note, live=False):
        status_label = {"open": "已核验开放", "closed": "已关闭或截止", "unverified": "当前状态未核实"}
        sid = f"S{len(sources) + 1}"
        url = entry.get("source_url")
        sources.append({"id": sid, "title": entry["title"], "url": url if official_parts(url) else None,
                        "page": None, "cell": None, "category": "招聘JD",
                        "collected_on": entry.get("collected_on"), "last_verified_at": entry.get("last_verified_at"),
                        "posting_status": state, "application_deadline": entry.get("application_deadline")})
        if live:
            sources[-1]["last_verified_at"] = now.isoformat()
        evidence.append({**sources[-1], "text": note, "source_kind": "availability_check"})
        paragraphs.append({"text": f"{entry['title']}：{status_label[state]}。{note}", "sources": [sid]})

    named = explicit_matches(question, jobs)
    if intent == "single" or named:
        if len(named) != 1:
            paragraphs.append({"text": "当前状态未核实。请提供知识库中一个具体岗位的完整名称或岗位编号。",
                               "sources": []})
        else:
            entry = named[0]
            status, note = verify_apple(entry, now, fetch)
            verified_live = status != "unverified"
            if status == "unverified" and snapshot_status(entry, now) == "closed":
                status, note = "closed", "维护记录显示该岗位已停用或截止，本次未核实到重新开放。"
            add(entry, status, note, live=verified_live)
    else:
        cities = [city for city in CITIES if city in question]
        families = {family for family, pattern in FAMILIES.items() if re.search(pattern, question, re.I)}
        if AI_ROLE.search(question):
            families.add("AI 技术")
        query = parse_job_query(question)
        wants_intern = bool(re.search(r"实习|\bintern\w*\b", question, re.I))
        wants_graduate = bool(re.search(r"校招|应届", question))
        fresh, pending = [], []
        for entry in jobs:
            j = entry.get("job") or {}
            status = snapshot_status(entry, now)
            if (status == "closed" or not official_parts(entry.get("source_url"))
                    or (cities and not set(cities).intersection(j.get("cities") or []))
                    or (families and j.get("family") not in families)
                    or (wants_intern and not wants_graduate and j.get("type") != "实习")
                    or (wants_graduate and not wants_intern and j.get("type") != "校招")):
                continue
            matched = compatibility(j, query) if query else "符合已筛条件"
            if matched is None:
                continue
            if status == "open" and matched == "符合已筛条件":
                fresh.append(entry)
            elif status == "unverified":
                pending.append(entry)
        fresh.sort(key=lambda item: parse_time(item["last_verified_at"]), reverse=True)
        for entry in fresh[:3]:
            add(entry, "open", f"维护核验时间：{entry['last_verified_at']}，投递前请再看官方页面。")
        if not fresh:
            paragraphs.append({"text": "本库没有符合条件、且在最近 7 天内经官方来源核实仍开放的岗位。"
                               "这不表示市场上没有此类岗位。",
                               "sources": []})
        if pending:
            paragraphs.append({"text": "待核实线索：以下仅是官方来源的岗位快照，不是可投推荐。",
                               "sources": []})
            pending.sort(key=lambda item: parse_time(item.get("collected_on"))
                         or datetime.min.replace(tzinfo=timezone.utc), reverse=True)
            for entry in pending[:2]:
                add(entry, "unverified", "请在雇主原页面核对招聘与资格状态。")
    return {"question": question, "answer": paragraphs, "sources": sources, "answer_mode": "job_availability",
            "insufficient_evidence": False, "evidence_count": len(sources), "evidence": evidence}
