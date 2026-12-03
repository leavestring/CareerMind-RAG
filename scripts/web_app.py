import argparse
import json
import re
from contextlib import ExitStack, nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from ask import (
    DEFAULT_CANDIDATES, DEFAULT_TOP_K, ROOT, answer_question, answer_result, select_evidence,
)
from chat_model import ChatModel, local_chat_model
from job_freshness import answer_live, label_historical_postings
from job_search import parse_job_query
from answer_intents import role_codes
from import_documents import MAX_REQUEST_BYTES, ImportErrorDetail, decode_uploads, import_documents


STATIC = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/styles.css": ("styles.css", "text/css; charset=utf-8"),
}
DATA = ROOT / "data"
MODELS = ROOT / "models"
RETRIEVAL_LOCK = Lock()
LOCAL_MODEL_LOCK = Lock()
GREETING = re.compile(r"(?:你好(?:呀|啊|哈|你好)?|您好|嗨|哈喽|哈啰|早上好|晚上好|hi|hello|hey)[\s!！。~～.]*",
                      re.IGNORECASE)
GENERAL_PROMPT = """你是 CareerMind 的通用聊天助手。用用户提问的语言直接、清楚地回答。
你可以使用自己的知识、推理和创作能力。没有提供知识库或实时搜索结果，不要声称已检索或核对来源。
涉及可能变化的信息时，明确指出哪些内容需要核实。"""
JOB_FACT = re.compile(
    r"(?:岗位|实习生|JD|招聘|校招|应届生通道).*(?:职责|要求|工作地点|到岗|出勤|证书|薪资|工资|还在招|还能投)",
    re.IGNORECASE,
)


def model_backend(config):
    if not isinstance(config, dict):
        raise ValueError("请检查模型配置。")
    match config.get("provider"):
        case "local":
            return lambda: local_chat_model(MODELS, 4, 120)
        case "api":
            address, model, key = (config.get(field, "") for field in ("base_url", "model", "api_key"))
            if any(not isinstance(value, str) for value in (address, model, key)) or not (
                address.strip() and model.strip()
            ):
                raise ValueError("请填写 API 地址和模型名称。")
            key = key.strip()
            if any(not 33 <= ord(character) <= 126 for character in key):
                raise ValueError("API Key 包含无效字符。")
            chat = ChatModel(address.strip(), model.strip(), key, 120)
            return lambda: nullcontext(chat)
        case _:
            raise ValueError("请选择生成模型。")


def ask_index(payload):
    question = payload.get("question")
    if not isinstance(question, str) or not 1 <= len(question.strip()) <= 3000:
        raise ValueError("请输入 1 至 3000 字符的问题。")
    question = question.strip()
    if GREETING.fullmatch(question):
        result = answer_result(question, {}, [{
            "text": "你好！我是 CareerMind。你想了解哪个岗位，还是想准备实习、校招、简历或面试？",
            "sources": [],
        }], "greeting")
        return {**result, "evidence": []}
    live = answer_live(question, DATA)
    if live is not None:
        return live
    config = payload.get("config")
    backend = model_backend(config)
    with RETRIEVAL_LOCK:
        groups = select_evidence(question, DATA, MODELS, 4, DEFAULT_TOP_K, DEFAULT_CANDIDATES, None, False)
    lock = LOCAL_MODEL_LOCK if config["provider"] == "local" else nullcontext()
    with lock, ExitStack() as stack:
        chat = None

        def get_chat():
            nonlocal chat
            if chat is None:
                chat = stack.enter_context(backend())
            return chat

        result = answer_question(question, groups, lambda: nullcontext(get_chat()), 800)
        if result["insufficient_evidence"] and not (
            parse_job_query(question) or role_codes(question) or JOB_FACT.search(question)
        ):
            text = get_chat().complete([
                {"role": "system", "content": GENERAL_PROMPT},
                {"role": "user", "content": question},
            ], None, 1200).strip()
            result["answer"] = [{"text": text, "sources": []}]
            result["answer_mode"] = "general"
            result["insufficient_evidence"] = False
    result["evidence"] = [
        {key: value for key, value in item.items() if key != "path"}
        for _, group in groups for item in group
    ]
    label_historical_postings(result, DATA)
    for source in result["sources"]:
        source.pop("path", None)
    return result


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content, media_type):
        self.send_response(status)
        self.send_header("Content-Type", media_type)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers()
        self.wfile.write(content)

    def send_json(self, status, value):
        self.reply(status, json.dumps(value, ensure_ascii=False).encode("utf-8"),
                   "application/json; charset=utf-8")

    def local_request(self):
        port = self.server.server_port
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host in {f"127.0.0.1:{port}", f"localhost:{port}"} and (
            origin is None or origin == f"http://{host}"
        )

    def do_GET(self):
        if not self.local_request():
            self.send_json(403, {"error": "请从本机地址打开 CareerMind。"})
        elif self.path in STATIC:
            filename, media_type = STATIC[self.path]
            self.reply(200, (ROOT / "web" / filename).read_bytes(), media_type)
        elif self.path == "/api/index":
            try:
                report = json.loads((DATA / "processed" / "embedding_report.json").read_text(encoding="utf-8"))
                database = report["database"]
                if not (DATA / database["path"] / "meta.json").is_file():
                    raise FileNotFoundError
                self.send_json(200, {"sources": report["input_sources"], "points": database["points"]})
            except (OSError, ValueError, KeyError):
                self.send_json(503, {"error": "找不到知识库索引，请先运行 scripts/embed_chunks.py。"})
        else:
            self.send_json(404, {"error": "页面不存在。"})

    def do_POST(self):
        if not self.local_request():
            self.send_json(403, {"error": "请从本机地址打开 CareerMind。"})
            return
        if self.path not in {"/api/ask", "/api/import"}:
            self.send_json(404, {"error": "接口不存在。"})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            is_import = self.path == "/api/import"
            limit = MAX_REQUEST_BYTES if is_import else 32768
            if self.headers.get_content_type() != "application/json" or not 0 < size <= limit:
                raise ValueError("请求格式或长度有误。")
            payload = json.loads(self.rfile.read(size))
            if not isinstance(payload, dict):
                raise ValueError("请求格式有误。")
            if is_import:
                files = decode_uploads(payload.get("files"))
                with RETRIEVAL_LOCK:
                    result = import_documents(DATA, MODELS, files)
            else:
                result = ask_index(payload)
        except ImportErrorDetail as error:
            self.send_json(422, {"error": str(error), "failures": error.failures})
        except FileNotFoundError:
            self.send_json(503, {"error": "缺少知识库索引或模型文件，请检查本地项目数据。"})
        except (ValueError, RuntimeError) as error:
            self.send_json(422, {"error": str(error)})
        except OSError:
            self.send_json(503, {"error": "暂时无法读取知识库或连接模型，请检查本地服务后重试。"})
        else:
            self.send_json(200, result)


def main():
    parser = argparse.ArgumentParser(description="启动本机 CareerMind RAG 聊天页面。")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"CareerMind http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
