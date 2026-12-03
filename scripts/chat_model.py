import json
import math
import os
import platform
import secrets
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from zipfile import ZipFile

from embeddings import download_model_file, download_verified_file


LOCAL_MODEL = "Qwen/Qwen2.5-1.5B-Instruct-GGUF"
LOCAL_REVISION = "91cad51170dc346986eccefdc2dd33a9da36ead9"
LOCAL_FILE = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LOCAL_SHA256 = "6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"
RUNTIME_TAG = "b11404"
RUNTIME_FILE = f"llama-{RUNTIME_TAG}-bin-win-cpu-x64.zip"
RUNTIME_SHA256 = "c583d6a9a34d21c9b9d5c4e30a36ebc390c72befb537ec6acc89caa2fd9d86bf"
LINUX_RUNTIME_FILE = f"llama-{RUNTIME_TAG}-bin-ubuntu-x64.tar.gz"
LINUX_RUNTIME_SHA256 = "294449da9072773d7e64e4d6ba22110cd52b0e1de17fbb0e60733c04c11dacdc"
LOOPBACK = {"localhost", "127.0.0.1", "::1"}


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, request, file, code, message, headers, new_url):
        return None


class ChatModel:
    def __init__(self, base_url, model, api_key, timeout, local_schema=False):
        parsed = urlsplit(base_url)
        loopback = parsed.hostname in LOOPBACK
        if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
                or not (parsed.scheme == "https" or parsed.scheme == "http" and loopback)):
            raise ValueError("模型地址必须是 HTTPS 或本机 HTTP，并使用 API 的基础地址，例如 /v1")
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.local_schema = local_schema
        self.opener = build_opener(NoRedirect(), ProxyHandler({})) if loopback else build_opener(NoRedirect())

    def complete(self, messages, schema, max_tokens):
        structured_local = self.local_schema and schema is not None
        payload = {"model": self.model, "messages": messages, "stream": structured_local,
                   "temperature": 0, "max_tokens": max_tokens}
        if structured_local:
            payload["response_format"] = {"type": "json_object", "schema": schema}
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request = Request(self.base_url + "/chat/completions", method="POST",
                          data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers=headers)
        try:
            with self.opener.open(request, timeout=self.timeout) as response:
                if structured_local:
                    return read_streamed_json(response)
                data = json.loads(response.read())
        except HTTPError as error:
            raise RuntimeError(f"生成模型返回 HTTP {error.code}") from error
        except (URLError, TimeoutError) as error:
            raise RuntimeError("生成模型连接失败或超时") from error
        try:
            choice = data["choices"][0]
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RuntimeError("生成模型返回的响应缺少正文") from error
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("生成模型没有返回完整回答，可增加 --max-tokens 后重试")
        return text


def read_streamed_json(response):
    pieces = []
    decoder = json.JSONDecoder()
    for line in response:
        if not line.startswith(b"data:"):
            continue
        event = line[5:].strip()
        if event == b"[DONE]":
            break
        choices = json.loads(event).get("choices", [])
        content = choices[0].get("delta", {}).get("content") if choices else None
        if not content:
            continue
        pieces.append(content)
        if "}" in content:
            text = "".join(pieces).lstrip()
            try:
                parsed, end = decoder.raw_decode(text)
            except ValueError:
                continue
            if isinstance(parsed, dict):
                return text[:end]
    return "".join(pieces)


def linux_runtime(model_dir):
    cache = model_dir / "llama.cpp" / RUNTIME_TAG
    folder = f"llama-{RUNTIME_TAG}"
    executable = cache / folder / "llama-server"
    if executable.is_file():
        return executable
    url = f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/{LINUX_RUNTIME_FILE}"
    archive = download_verified_file(cache / LINUX_RUNTIME_FILE, url, LINUX_RUNTIME_SHA256)
    with TemporaryDirectory(dir=cache) as temporary:
        staging = Path(temporary)
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(staging, filter="data")
        staged_runtime = staging / folder
        candidate = staged_runtime / "llama-server"
        if not candidate.is_file() or not os.access(candidate, os.X_OK):
            raise RuntimeError("llama.cpp Linux 发布包缺少可执行的 llama-server")
        try:
            staged_runtime.rename(cache / folder)
        except OSError:
            if not executable.is_file():
                raise
    return executable


def ensure_local_assets(model_dir):
    if sys.platform.startswith("linux") and platform.machine().casefold() in {"x86_64", "amd64"}:
        executable = linux_runtime(model_dir)
    elif os.name == "nt":
        executable = model_dir / "llama.cpp" / RUNTIME_TAG / "llama-server.exe"
    else:
        raise RuntimeError("本地自动安装支持 Windows x64 和 Linux x86_64，其他系统可使用 --provider api")
    if os.name == "nt" and not executable.is_file():
        print("正在下载 Windows CPU 版 llama.cpp 到项目模型目录……", file=sys.stderr, flush=True)
        url = f"https://github.com/ggml-org/llama.cpp/releases/download/{RUNTIME_TAG}/{RUNTIME_FILE}"
        archive = download_verified_file(executable.parent / RUNTIME_FILE, url, RUNTIME_SHA256)
        with TemporaryDirectory(dir=executable.parent) as temporary:
            staging = Path(temporary)
            with ZipFile(archive) as bundle:
                for item in bundle.infolist():
                    name = Path(item.filename).name
                    if not item.is_dir() and (name.endswith(".dll") or name == executable.name):
                        with bundle.open(item) as source, (staging / name).open("wb") as target:
                            shutil.copyfileobj(source, target)
            if not (staging / executable.name).is_file():
                raise RuntimeError("llama.cpp 发布包缺少 llama-server.exe")
            for library in staging.glob("*.dll"):
                library.replace(executable.parent / library.name)
            (staging / executable.name).replace(executable)

    model_cache = model_dir / "qwen2.5-1.5b-instruct" / LOCAL_REVISION
    if not (model_cache / LOCAL_FILE).is_file():
        print("正在下载约 1.1 GB 的 Qwen 模型到项目模型目录……", file=sys.stderr, flush=True)
    model_path = download_model_file(model_cache, LOCAL_MODEL, LOCAL_REVISION, LOCAL_FILE, LOCAL_SHA256)
    return executable, model_path


def free_loopback_port():
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return listener.getsockname()[1]


def wait_until_ready(process, base_url, timeout):
    opener = build_opener(NoRedirect(), ProxyHandler({}))
    deadline = time.monotonic() + min(timeout, 60)
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"本地 llama-server 启动失败，退出码 {process.returncode}")
        try:
            with opener.open(base_url + "/health", timeout=1) as response:
                if json.load(response).get("status") == "ok" and process.poll() is None:
                    return
        except (URLError, TimeoutError, ValueError):
            pass
        time.sleep(0.2)
    raise RuntimeError("等待本地生成模型启动超时")


@contextmanager
def local_chat_model(model_dir, threads, timeout):
    executable, model_path = ensure_local_assets(model_dir)
    port = free_loopback_port()
    base_url = f"http://127.0.0.1:{port}"
    token = secrets.token_urlsafe(24)
    flags = subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0
    command = [
        str(executable), "--model", str(model_path), "--host", "127.0.0.1", "--port", str(port),
        "--api-key", token, "--ctx-size", "8192", "--parallel", "1", "--n-gpu-layers", "0",
        "--threads", str(threads), "--no-webui", "--no-warmup", "--timeout", str(math.ceil(timeout)),
    ]
    process = subprocess.Popen(command, cwd=executable.parent, stdin=subprocess.DEVNULL,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags)
    try:
        wait_until_ready(process, base_url, timeout)
        yield ChatModel(base_url + "/v1", LOCAL_MODEL, token, timeout, local_schema=True)
    finally:
        if process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
