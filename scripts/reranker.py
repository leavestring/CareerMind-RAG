from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from embeddings import HF_ENDPOINT, download_model_file, padded_inputs


MODEL = "Xenova/bge-reranker-base"
REVISION = "280bcc27a84e0b898c251e06fddb25171bd9b101"
TOKENIZER_FILE = "tokenizer.json"
MODEL_FILE = "onnx/model_int8.onnx"
FILES = {
    TOKENIZER_FILE: "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
    MODEL_FILE: "2059d8ef0b6e935b4845e11b38c9af9e9e2e7b91f69fc99efe03254e0a7da8d3",
}
MAX_LENGTH = 512
QUERY_TOKEN_LIMIT = 400
STRIDE = 48


def get_reranker_file(cache, name, endpoint=HF_ENDPOINT):
    return download_model_file(cache, MODEL, REVISION, name, FILES[name], endpoint)


class BGEReranker:
    def __init__(self, cache: Path, threads: int, batch_size: int, endpoint=HF_ENDPOINT):
        self.tokenizer = Tokenizer.from_file(str(get_reranker_file(cache, TOKENIZER_FILE, endpoint)))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()
        self.query_tokenizer = Tokenizer.from_str(self.tokenizer.to_str())
        self.tokenizer.enable_truncation(max_length=MAX_LENGTH, stride=STRIDE, strategy="only_second")
        self.pad_id = self.tokenizer.token_to_id("<pad>")
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        model_path = get_reranker_file(cache, MODEL_FILE, endpoint)
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_names = {item.name for item in self.session.get_inputs()}
        self.batch_size = batch_size
        if self.pad_id is None or "logits" not in {item.name for item in self.session.get_outputs()}:
            raise RuntimeError("Unexpected BGE tokenizer or ONNX model signature")

    def score(self, query, documents):
        if not documents:
            return []
        if len(self.query_tokenizer.encode(query, add_special_tokens=False).ids) > QUERY_TOKEN_LIMIT:
            raise ValueError(f"Reranking requires a query of at most {QUERY_TOKEN_LIMIT} BGE tokens")

        windows = []
        for index, entry in enumerate(self.tokenizer.encode_batch([(query, text) for text in documents])):
            windows.extend((index, window) for window in [entry, *entry.overflowing])
        windows.sort(key=lambda item: len(item[1].ids))
        scores = [float("-inf")] * len(documents)
        for offset in range(0, len(windows), self.batch_size):
            batch = windows[offset:offset + self.batch_size]
            inputs, _ = padded_inputs([entry for _, entry in batch], self.pad_id, self.input_names)
            logits, = self.session.run(["logits"], inputs)
            if logits.shape not in {(len(batch),), (len(batch), 1)} or not np.isfinite(logits).all():
                raise RuntimeError("BGE returned invalid relevance scores")
            for (index, _), score in zip(batch, logits.reshape(-1), strict=True):
                scores[index] = max(scores[index], float(score))
        return scores
