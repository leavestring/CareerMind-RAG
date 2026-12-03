import re
from dataclasses import dataclass

from qdrant_client import models


FAMILIES = {
    "产品运营": r"产品运营|运营|产品经理",
    "市场": r"市场",
    "销售": r"销售",
    "财务": r"财务|核算会计|审计",
    "人力": r"人力|HRBP",
    "供应链": r"供应链|采购",
    "工程制造": r"制造|工艺|结构设计|机械岗",
    "AI 技术": r"AI\s*(?:工程|技术)|算法|智能体开发",
}
CITIES = "北京 上海 广州 深圳 杭州 苏州 南京 成都 重庆 武汉 西安 天津 宁波 合肥 长沙 青岛 济南 郑州 无锡 东莞 佛山 厦门 福州 沈阳 大连 南昌 南宁 贵阳 昆明 石家庄 珠海 哈尔滨 长春 兰州 太原 呼和浩特 海口 银川 西宁 乌鲁木齐 拉萨 香港 澳门 绍兴 嘉兴 温州 台州 金华 湖州 惠州 中山 常州 南通 烟台".split()
DEGREES = {"大专": "大专", "专科": "大专", "本科": "本科", "硕士": "硕士", "研究生": "硕士", "博士": "博士"}
MAJORS = {
    "会计学": "会计", "会计": "会计", "财务管理": "财务管理", "机械设计制造及其自动化": "机械",
    "机械工程": "机械", "机械": "机械", "工业设计": "工业设计", "工商管理": "工商管理",
    "人力资源管理": "人力资源管理", "计算机": "计算机", "人工智能": "人工智能",
    "统计学": "统计", "市场营销": "市场营销", "物流管理": "物流管理", "英语": "英语",
    "金融": "金融", "电气": "电气", "汉语言文学": "汉语言文学",
}
PROFILE = r"(?:我(?:是|读|学)?|本人(?:是|读|学)?|专业[是为：:]?|学的(?:是)?)"
ADVICE = re.compile(r"简历|面试|经验|怎么准备|校招流程")


@dataclass(frozen=True)
class JobQuery:
    families: tuple
    cities: tuple
    types: tuple
    degree: str | None
    major: str | None
    year: int | None
    days: int | None
    months: int | None
    summer: bool


def profile_value(question, terms):
    options = "|".join(terms)
    match = re.search(PROFILE + r"\s*(" + options + r")", question)
    return terms[match[1]] if match else None


def parse_job_query(question):
    cities = tuple(re.findall("|".join(CITIES), question))
    major = profile_value(question, MAJORS)
    role_query = re.sub(PROFILE + r"\s*(?:" + "|".join(MAJORS) + r")(?:专业)?", "", question)
    families = tuple(family for family, pattern in FAMILIES.items() if re.search(pattern, role_query, re.I))
    types = tuple(kind for kind, pattern in (("实习", "实习"), ("校招", "校招|应届生通道"))
                  if re.search(pattern, question))
    year = re.search(r"(?<!\d)(20\d{2}|\d{2})\s*(?:届|年毕业)", question)
    day = re.search(r"(?:每周|一周)[^，。；！？\d一二两三四五六七]{0,12}([1-7一二两三四五六七])\s*(?:个工作日|天)", question)
    month = re.search(r"(?:能|可|可以|只能|最多)(?:连续)?实习\s*([1-9]\d*|[一二两三四五六七八九])\s*个?月", question)
    degree = profile_value(question, DEGREES)
    degree = degree or next((value for key, value in DEGREES.items()
                             if re.search(key + r"(?:在读|生|，|,|学历)", question)), None)
    if not (families or types or re.search(r"岗位|到岗|招聘", question)):
        return None
    if not any((cities, major, degree, year, day, month)) or (ADVICE.search(question) and not (day or month)):
        return None
    return JobQuery(families, cities, types or (("实习",) if day or month else ()), degree,
                    major, 2000 + int(year[1]) if year and len(year[1]) == 2 else int(year[1]) if year else None,
                    quantity(day), quantity(month), bool(re.search(r"暑期|暑假", question)))


def quantity(match):
    if not match:
        return None
    value = match[1].replace("两", "二")
    return int(value) if value.isdecimal() else "零一二三四五六七八九".index(value)


def compatibility(job, query):
    days = job.get("summer_days", job.get("days")) if query.summer else job.get("days")
    checks = [
        (query.cities, job.get("cities"), lambda: bool(set(query.cities) & set(job["cities"]))),
        (query.types, job.get("type"), lambda: job["type"] in query.types),
        (query.degree, job.get("degrees"), lambda: query.degree in job["degrees"]),
        (query.year, job.get("years"), lambda: query.year in job["years"]),
        (query.days, days, lambda: days <= query.days),
        (query.months, job.get("months"), lambda: job["months"] <= query.months),
    ]
    if query.major and job.get("majors"):
        checks.append((query.major, job["majors"], lambda: query.major in job["majors"]))
    elif job.get("major_note"):
        checks.append((query.major, None, None))
    if any(wanted and supplied is not None and not matches() for wanted, supplied, matches in checks):
        return None
    return "待核实" if any(wanted and supplied is None for wanted, supplied, _ in checks) else "符合已筛条件"


def metadata_filter(key, value):
    return models.FieldCondition(key=key, match=models.MatchValue(value=value))


def eligible_jobs(db, collection, query, family):
    conditions = [metadata_filter("metadata.category", "招聘JD")]
    if family:
        conditions.append(metadata_filter("metadata.job.family", family))
    offset = None
    jobs = {}
    while True:
        points, offset = db.scroll(collection, scroll_filter=models.Filter(must=conditions),
                                   offset=offset, limit=128, with_payload=["source_id", "metadata.job"])
        for point in points:
            job = point.payload["metadata"].get("job")
            if job and (status := compatibility(job, query)):
                jobs[point.payload["source_id"]] = status
        if offset is None:
            return jobs
