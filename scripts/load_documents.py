import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlparse
from zipfile import BadZipFile

import yaml
from bs4 import BeautifulSoup
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from docx.table import Table
from markdown_it import MarkdownIt
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from pipeline_io import write_output


ROOT = Path(__file__).resolve().parents[1]
MARKDOWN = MarkdownIt("commonmark", {"html": True}).enable(["table", "strikethrough"])
CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u00ad\u200b\ufeff]")
LIGATURES = str.maketrans({"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ff", "ﬅ": "st", "ﬆ": "st"})
FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.S)
BLOCKS = "article, blockquote, dd, div, dl, dt, h1, h2, h3, h4, h5, h6, li, ol, p, pre, section, table, ul"
NOISE = "script, style, template, noscript, svg, iframe, nav, footer, button, [hidden], [aria-hidden=true]"


def clean(text):
    text = unicodedata.normalize("NFC", text).translate(LIGATURES)
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    text = CONTROL.sub("", text)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(line.rstrip() for line in text.split("\n"))).strip("\n")


def value_text(value):
    if value is None:
        return None
    return str(value).strip() or None


def author_names(value):
    values = value if isinstance(value, list) else [value]
    names = (value_text(item.get("name") if isinstance(item, dict) else item) for item in values)
    return list(dict.fromkeys(name for name in names if name))


def markup_text(node, extra_noise=""):
    for item in reversed(node.select(NOISE + extra_noise)):
        item.decompose()
    for item in node.select("br"):
        item.replace_with("\n")
    for row in reversed(node.select("tr")):
        cells = row.find_all(["td", "th"], recursive=False)
        values = [" ".join(cell.get_text().split()) for cell in cells]
        row.replace_with("\n" + "\t".join(values))
    for item in node.select(BLOCKS):
        item.insert_before("\n")
        item.append("\n")
    return clean(node.get_text())


def html_node(markup):
    return BeautifulSoup(markup, "html.parser")


def html_meta(soup, *names):
    for name in names:
        tag = soup.find("meta", attrs={"name": name}) or soup.find("meta", property=name)
        if tag and (content := value_text(tag.get("content"))):
            return content
    return None


def schema_objects(soup):
    for script in soup.select('script[type="application/ld+json"]'):
        try:
            value = json.loads(script.string or "")
        except ValueError:
            continue
        objects = value if isinstance(value, list) else [value]
        for obj in objects:
            if isinstance(obj, dict):
                yield obj
                yield from (child for child in obj.get("@graph") or [] if isinstance(child, dict))


def typed_schema(objects, type_name):
    for obj in objects:
        types = obj.get("@type")
        if types == type_name or isinstance(types, list) and type_name in types:
            return obj
    return {}


def select_paragraphs(body, first, stop):
    paragraphs = [p.get_text(" ", strip=True) for p in body.find_all("p", recursive=False)]
    start_index = next((i for i, text in enumerate(paragraphs) if text.startswith(first)), None)
    end_index = next((i for i, text in enumerate(paragraphs) if text.startswith(stop)), None)
    if start_index is None or end_index is None or start_index >= end_index:
        raise ValueError("正文段落边界不存在或顺序不正确")
    return "\n\n".join(paragraphs[start_index:end_index])


def apple_description(soup, metadata):
    marker = "window.__staticRouterHydrationData = JSON.parse("
    script = next((tag.string for tag in soup.find_all("script") if marker in (tag.string or "")), None)
    if script is None:
        return ""
    encoded, _ = json.JSONDecoder().raw_decode(script.split(marker, 1)[1].lstrip())
    job = json.loads(encoded)["loaderData"]["jobDetails"]["jobsData"]
    metadata["title"] = job.get("postingTitle")
    metadata["published_at"] = job.get("postingDateMeta")
    locations = ", ".join(item["name"] for item in job.get("locations", []) if item.get("name"))
    sections = [
        metadata["title"],
        locations,
        *(f"{heading}\n{markup_text(html_node(job[key]))}" for key, heading in (
            ("jobSummary", "Summary"),
            ("description", "Description"),
            ("responsibilities", "Responsibilities"),
            ("minimumQualifications", "Minimum qualifications"),
            ("preferredQualifications", "Preferred qualifications"),
        ) if job.get(key)),
    ]
    return "\n\n".join(section for section in sections if section)


def html_document(path, entry):
    soup = html_node(path.read_bytes())
    objects = list(schema_objects(soup))
    job = typed_schema(objects, "JobPosting")
    article = typed_schema(objects, "Article") or typed_schema(objects, "BlogPosting")
    canonical = soup.select_one('link[rel="canonical"]')
    metadata = {
        "title": article.get("headline") or job.get("title") or html_meta(soup, "og:title"),
        "authors": author_names(article.get("author") or html_meta(soup, "author", "article:author")),
        "published_at": article.get("datePublished") or job.get("datePosted") or html_meta(soup, "article:published_time"),
        "source_url": (canonical.get("href") if canonical else None) or html_meta(soup, "og:url"),
        "publisher": html_meta(soup, "og:site_name"),
    }
    host = urlparse(entry.get("source_url") or metadata["source_url"] or "").hostname
    if host == "jobs.apple.com":
        text = apple_description(soup, metadata)
        if text:
            return metadata, [("document", 1, text)]
    if host == "careers.statestreet.com":
        description = job.get("description")
        if not description:
            raise ValueError("招聘快照缺少 JobPosting 正文")
        if "the job you are trying to apply for has been filled" in soup.get_text(" ", strip=True).casefold():
            metadata["posting_status"] = "closed_at_capture"
        location = job.get("jobLocation", {})
        address = location.get("address", {}) if isinstance(location, dict) else {}
        city = address.get("addressLocality")
        text = markup_text(html_node(html.unescape(description)))
        return metadata, [("document", 1, "\n\n".join(filter(None, [city, text])))]

    selectors = {
        "ac.nowcoder.com": ".post-topic-des",
        "aiida.net": ".blog-post-content",
        "api-cdn.nowcoder.com": ".feed-content-text",
        "docs.langchain.com": "#content",
        "jobs.ultraai.site": ".dossier-content",
        "talent.baidu.com": '[class^="detail-content__"]',
        "www.anthropic.com": "[class*='_body']",
        "www.digitforce.com": ".df-mobile-compact-section",
    }
    selector = entry.get("html_selector") or selectors.get(host)
    if selector:
        body = soup.select_one(selector)
        if body is None:
            raise ValueError(f"正文节点不存在 {selector}")
    else:
        body = soup.select_one("article, main, [role=main]") or soup.body or soup

    heading = body.find("h1") or soup.find("h1")
    metadata["title"] = (heading.get_text(" ", strip=True) if heading else None) or metadata["title"]
    if time_tag := soup.select_one("article header time[datetime]"):
        metadata["published_at"] = metadata["published_at"] or time_tag["datetime"]
    if not metadata["authors"]:
        byline = soup.select_one(".user-nickname, .discuss-topic-head .post-name, .blog-post-author, [rel=author]")
        if byline:
            metadata["authors"] = author_names(byline.get_text(" ", strip=True).removeprefix("by "))
    if entry.get("html_first_paragraph") and entry.get("html_stop_before"):
        text = select_paragraphs(body, entry["html_first_paragraph"], entry["html_stop_before"])
    else:
        if host == "talent.baidu.com":
            for detail in body.select('[class^="post-subtitle-item__"]')[1:]:
                detail.insert_before(" · ")
        text = markup_text(body, ", summary, [class^='footer__'], [class^='post-button'], [class^='bg-short-name__']")
    return metadata, [("document", 1, text)]


def markdown_text(text):
    return markup_text(html_node(MARKDOWN.render(text)))


def markdown_document(path):
    text = path.read_text(encoding="utf-8-sig")
    metadata = {}
    if match := FRONT_MATTER.match(text):
        fields = yaml.safe_load(match[1])
        if isinstance(fields, dict):
            metadata = {
                "title": value_text(fields.get("title")),
                "authors": author_names(fields.get("authors") or fields.get("author")),
                "published_at": value_text(fields.get("date")),
                "source_url": value_text(fields.get("source_url") or fields.get("source")),
            }
            text = text[match.end():]
    if not metadata.get("title"):
        if heading := re.search(r"^#\s+(.+)$", text, re.M):
            metadata["title"] = markdown_text(heading[1])
    return metadata, [("document", 1, markdown_text(text))]


def pdf_document(path):
    pdf = PdfReader(path)
    props = pdf.metadata
    metadata = {
        "title": value_text(props.title) if props else None,
        "authors": author_names(props.author) if props else [],
        "page_count": len(pdf.pages),
    }
    pages = [
        ("page", index, (page.extract_text() or "").replace("\uf06c", "•"))
        for index, page in enumerate(pdf.pages, 1)
    ]
    return metadata, pages


def word_document(path):
    doc = Document(path)
    props = doc.core_properties
    metadata = {"title": value_text(props.title), "authors": author_names(props.author)}
    blocks = []
    for block in doc.iter_inner_content():
        if isinstance(block, Table):
            blocks.append("\n".join("\t".join(cell.text for cell in row.cells) for row in block.rows))
        else:
            blocks.append(block.text)
    return metadata, [("document", 1, "\n\n".join(blocks))]


def notebook_document(path):
    notebook = json.loads(path.read_bytes())
    notebook_meta = notebook.get("metadata", {})
    metadata = {"title": value_text(notebook_meta.get("title")), "authors": author_names(notebook_meta.get("authors"))}
    units = []
    for number, cell in enumerate(notebook["cells"], 1):
        kind = cell.get("cell_type")
        if kind in {"markdown", "code", "raw"}:
            source = "".join(cell.get("source", ""))
            units.append((f"cell_{kind}", number, markdown_text(source) if kind == "markdown" else source))
    return metadata, units


LOADERS = {
    ".pdf": pdf_document,
    ".docx": word_document,
    ".md": markdown_document,
    ".markdown": markdown_document,
    ".html": html_document,
    ".htm": html_document,
    ".ipynb": notebook_document,
    ".txt": lambda path: ({}, [("document", 1, path.read_text(encoding="utf-8-sig"))]),
}


def load_document(data_dir, entry, collected_on):
    path = data_dir / entry["path"]
    if not path.resolve().is_relative_to((data_dir / "raw").resolve()):
        raise ValueError("源文件必须位于 data/raw 中")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if entry.get("sha256") and digest != entry["sha256"]:
        raise ValueError("源文件与来源清单中的 SHA-256 不一致")
    suffix = path.suffix.lower()
    loader = LOADERS[suffix]
    extracted, units = loader(path, entry) if loader is html_document else loader(path)
    source_path = path.relative_to(data_dir).as_posix()
    source_id = hashlib.sha256(source_path.encode("utf-8")).hexdigest()[:24]
    authors = author_names(entry["authors"]) if "authors" in entry else extracted.get("authors", [])
    metadata = {
        "source_path": source_path,
        "source_url": entry.get("source_url") or extracted.get("source_url"),
        "original_url": entry.get("original_url"),
        "resolved_url": entry.get("resolved_url"),
        "title": entry.get("title") or extracted.get("title") or path.stem,
        "authors": authors,
        "author_source": ("source_manifest" if "authors" in entry else "document") if authors else None,
        "publisher": entry.get("publisher") or extracted.get("publisher"),
        "category": entry.get("category"),
        "format": suffix.removeprefix("."),
        "source_kind": entry.get("kind"),
        "published_at": entry.get("published_at") or extracted.get("published_at"),
        "collected_on": entry.get("collected_on", collected_on) if entry.get("status") == "saved" else None,
        "sha256": digest,
        "page_count": extracted.get("page_count"),
        "posting_status": entry.get("posting_status") or extracted.get("posting_status"),
        "job": entry.get("job"),
    }
    warnings = []
    records = []
    for unit_type, position, raw_text in units:
        text = clean(raw_text)
        if not text.strip():
            if unit_type == "page":
                warnings.append({"page": position, "reason": "no_extractable_text"})
            continue
        if "\ufffd" in text and unit_type == "page":
            warnings.append({"page": position, "reason": "replacement_characters_in_text"})
        is_cell = unit_type.startswith("cell_")
        records.append({
            "id": f"{source_id}:{unit_type}:{position}",
            "source_id": source_id,
            "text": text,
            "metadata": {
                **metadata,
                "unit_type": "cell" if is_cell else unit_type,
                "page": position if unit_type == "page" else None,
                "cell": position if is_cell else None,
                "cell_type": unit_type.removeprefix("cell_") if is_cell else None,
            },
        })
    return records, warnings


def run(data_dir):
    manifest_path = data_dir / "sources.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig")) if manifest_path.exists() else {}
    entries = manifest.get("entries", [])
    local_entries = {entry["path"]: entry for entry in entries if entry.get("status") == "saved"}
    raw_dir = data_dir / "raw"
    if not raw_dir.is_dir():
        raise FileNotFoundError(raw_dir)
    for path in sorted(raw_dir.rglob("*")):
        if path.is_file() and path.suffix.lower() in LOADERS:
            relative_path = path.relative_to(data_dir).as_posix()
            local_entries.setdefault(relative_path, {"path": relative_path})
    if not local_entries:
        raise ValueError("data/raw 中没有可加载的文件")

    report = {
        "source_count": len(local_entries),
        "loaded_sources": 0,
        "record_count": 0,
        "reference_only_count": sum(entry.get("status") == "reference_only" for entry in entries),
        "sources": [],
    }
    records = []
    for source in local_entries.values():
        summary = {"path": source["path"]}
        report["sources"].append(summary)
        try:
            extracted, warnings = load_document(data_dir, source, manifest.get("collected_on"))
            summary["warnings"] = warnings
            if not extracted:
                raise ValueError("没有可提取的正文")
        except (OSError, ValueError, KeyError, TypeError, BadZipFile, PackageNotFoundError, PyPdfError, yaml.YAMLError) as error:
            summary.update(status="failed", error=str(error))
            continue
        records.extend(extracted)
        report["loaded_sources"] += 1
        summary.update(status="loaded", records=len(extracted))
    report["record_count"] = len(records)
    report["corpus_written"] = report["loaded_sources"] == report["source_count"]

    output = data_dir / "processed"
    output.mkdir(parents=True, exist_ok=True)
    if report["corpus_written"]:
        write_output(output / "documents.jsonl", (json.dumps(record, ensure_ascii=False) + "\n" for record in records))
    write_output(output / "report.json", [json.dumps(report, ensure_ascii=False, indent=2) + "\n"])
    print(f"Loaded {report['loaded_sources']}/{report['source_count']} sources into {len(records)} records.")
    print(output / "report.json")
    return 0 if report["corpus_written"] else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Load raw CareerMind documents into clean JSONL records.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Directory containing raw/ and sources.json.")
    raise SystemExit(run(parser.parse_args().data_dir.resolve()))
