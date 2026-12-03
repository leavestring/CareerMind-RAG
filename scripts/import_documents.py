import base64
import binascii
import json
import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from embed_chunks import HF_ENDPOINT, REVISION, run as embed
from load_documents import LOADERS, run as load
from split_documents import run as split


MAX_FILES = 12
MAX_UPLOAD_BYTES = 24 * 1024 * 1024
MAX_REQUEST_BYTES = MAX_UPLOAD_BYTES * 4 // 3 + 32768
INDEX_REPORT = "embedding_report.json"
PROCESSED_FILES = ("documents.jsonl", "report.json", "chunks.jsonl", "chunk_report.json", INDEX_REPORT)
INVALID_NAME = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
RESERVED_NAME = re.compile(r"(?:CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[1-9¹²³]|LPT[1-9¹²³])", re.I)


class ImportErrorDetail(ValueError):
    def __init__(self, message, failures):
        super().__init__(message)
        self.failures = failures


def decode_uploads(entries):
    if not isinstance(entries, list) or not 1 <= len(entries) <= MAX_FILES:
        raise ValueError(f"每次请选择 1 至 {MAX_FILES} 个文件。")
    files = {}
    seen = set()
    total = 0
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("文件上传格式有误。")
        name, body = entry.get("name"), entry.get("content")
        if (not isinstance(name, str) or not 1 <= len(name) <= 150 or INVALID_NAME.search(name)
                or name != name.strip(" .") or RESERVED_NAME.fullmatch(name.partition(".")[0].rstrip())):
            raise ValueError("文件名不受支持，请重命名后重试。")
        if Path(name).suffix.lower() not in LOADERS:
            raise ValueError(f"{name} 的文件格式不受支持。")
        if name.casefold() in seen:
            raise ValueError(f"本次选择包含同名文件：{name}。")
        try:
            content = base64.b64decode(body, validate=True)
        except (TypeError, ValueError, binascii.Error):
            raise ValueError(f"{name} 的文件内容无法读取。") from None
        if not content:
            raise ValueError(f"{name} 是空文件。")
        total += len(content)
        if total > MAX_UPLOAD_BYTES:
            raise ValueError("所选文件合计不能超过 24 MB。")
        seen.add(name.casefold())
        files[name] = content
    return files


def publish(data_dir, staging, batch):
    processed = data_dir / "processed"
    processed.mkdir(exist_ok=True)
    backup = staging / "previous"
    backup.mkdir()
    for name in PROCESSED_FILES:
        if (processed / name).exists():
            shutil.copy2(processed / name, backup / name)
    imported = data_dir / "raw" / "网页导入"
    imported.mkdir(exist_ok=True)
    destination = imported / batch.name
    batch.rename(destination)
    replaced = []
    try:
        for name in PROCESSED_FILES:
            (staging / "processed" / name).replace(processed / name)
            replaced.append(name)
    except OSError:
        for name in reversed(replaced):
            if (backup / name).exists():
                (backup / name).replace(processed / name)
            else:
                (processed / name).unlink()
        destination.rename(batch)
        raise


def import_documents(data_dir, models_dir, files):
    with TemporaryDirectory(prefix="careermind-import-", dir=data_dir) as directory:
        staging = Path(directory)
        raw = data_dir / "raw"
        if raw.exists():
            shutil.copytree(raw, staging / "raw")
        else:
            (staging / "raw").mkdir()
        manifest = data_dir / "sources.json"
        if manifest.is_file():
            shutil.copy2(manifest, staging / manifest.name)
        upload_root = staging / "raw" / "网页导入"
        for candidate in upload_root.rglob("*"):
            if candidate.is_file() and candidate.name in files and candidate.read_bytes() == files[candidate.name]:
                raise ValueError(f"{candidate.name} 已导入。")
        batch = upload_root / uuid4().hex
        batch.mkdir(parents=True)
        for name, content in files.items():
            (batch / name).write_bytes(content)

        if load(staging):
            report = json.loads((staging / "processed" / "report.json").read_text(encoding="utf-8"))
            failures = [
                {"file": Path(row["path"]).name, "error": row["error"]}
                for row in report["sources"] if row["status"] == "failed"
            ]
            raise ImportErrorDetail("有文档无法解析，当前知识库未更新。", failures)
        split(staging, 850, 1000, 120)
        embed(staging, models_dir / "multilingual-e5-small" / REVISION, 12, 4, HF_ENDPOINT,
              store_path=data_dir / "vector_store")
        report = json.loads((staging / "processed" / INDEX_REPORT).read_text(encoding="utf-8"))
        raw.mkdir(exist_ok=True)
        publish(data_dir, staging, batch)
    return {"imported": list(files), "sources": report["input_sources"], "points": report["database"]["points"]}
