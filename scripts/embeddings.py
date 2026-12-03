import hashlib
import shutil
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL = "intfloat/multilingual-e5-small"
REVISION = "ccc66d3bcd826f577e26b9a4072cc5fe3a7ad6a3"
MODEL_FILE = "onnx/model_qint8_avx512_vnni.onnx"
TOKENIZER_FILE = "tokenizer.json"
FILES = {
    MODEL_FILE: "dd476dd0c2514e9b9be83aeb3853fac0763e0bdf4a71645407587d77c48a2d88",
    TOKENIZER_FILE: "0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39",
}
DIMENSIONS = 384
MAX_TOKENS = 512
HF_ENDPOINT = "https://huggingface.co"


def file_digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def get_model_file(cache, name, endpoint=HF_ENDPOINT):
    return download_model_file(cache, MODEL, REVISION, name, FILES[name], endpoint)


def download_model_file(cache, repository, revision, name, expected, endpoint=HF_ENDPOINT):
    url = f"{endpoint.rstrip('/')}/{repository}/resolve/{revision}/{name}?download=true"
    return download_verified_file(cache / name, url, expected)


def download_verified_file(path, url, expected):
    if path.is_file() and file_digest(path) == expected:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        with NamedTemporaryFile(dir=path.parent, suffix=".download", delete=False) as file:
            temporary = Path(file.name)
        try:
            request = Request(url, headers={"User-Agent": "CareerMind/1.0"})
            with urlopen(request, timeout=30) as response, temporary.open("wb") as file:
                shutil.copyfileobj(response, file, length=1024 * 1024)
            if file_digest(temporary) != expected:
                raise ValueError(f"SHA-256 mismatch for {path.name}")
            temporary.replace(path)
            return path
        except (HTTPError, URLError, TimeoutError):
            if attempt == 2:
                raise
        finally:
            temporary.unlink(missing_ok=True)


def load_tokenizer(cache, endpoint=HF_ENDPOINT):
    tokenizer = Tokenizer.from_file(str(get_model_file(cache, TOKENIZER_FILE, endpoint)))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


def padded_inputs(entries, pad_id, input_names):
    length = max(len(entry.ids) for entry in entries)
    input_ids = np.full((len(entries), length), pad_id, dtype=np.int64)
    mask = np.zeros_like(input_ids)
    type_ids = np.zeros_like(input_ids)
    for row, entry in enumerate(entries):
        count = len(entry.ids)
        input_ids[row, :count] = entry.ids
        mask[row, :count] = entry.attention_mask
        type_ids[row, :count] = entry.type_ids
    tensors = {"input_ids": input_ids, "attention_mask": mask, "token_type_ids": type_ids}
    return {key: tensors[key] for key in input_names}, mask


class E5Encoder:
    def __init__(self, tokenizer, model_path, threads):
        self.tokenizer = tokenizer
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.pad_id = tokenizer.token_to_id("<pad>")
        if self.pad_id is None or "last_hidden_state" not in {item.name for item in self.session.get_outputs()}:
            raise RuntimeError("Unexpected tokenizer or ONNX model signature")

    def encode(self, texts, kind="passage"):
        if kind not in {"passage", "query"} or not texts:
            raise ValueError("Expected non-empty texts with an E5 passage or query prefix")
        entries = self.tokenizer.encode_batch([f"{kind}: {text}" for text in texts])
        length = max(len(entry.ids) for entry in entries)
        if length > MAX_TOKENS:
            raise ValueError(f"E5 input has {length} tokens, exceeding {MAX_TOKENS}")
        tensors, mask = padded_inputs(entries, self.pad_id, self.input_names)
        hidden, = self.session.run(["last_hidden_state"], tensors)
        weights = mask[:, :, None].astype(hidden.dtype)
        pooled = (hidden * weights).sum(axis=1) / weights.sum(axis=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True)
        if pooled.shape != (len(texts), DIMENSIONS) or not np.isfinite(pooled).all() or (norms == 0).any():
            raise RuntimeError("E5 returned invalid embeddings")
        return pooled / norms
