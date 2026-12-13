"""A persistent, local-only Transformer adapter compatible with the existing model environment."""
import atexit
import base64
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import monotonic
from typing import Protocol

import numpy as np

from .documents import ROOT, RagError


class Embedder(Protocol):
    @property
    def identity(self) -> dict: ...

    def encode_documents(self, texts: list[str]) -> np.ndarray: ...

    def encode_query(self, text: str) -> np.ndarray: ...


@dataclass(frozen=True)
class EmbeddingConfig:
    path: Path = ROOT / "models/bert-base-chinese"
    model: str = "bert-base-chinese"
    version: str = "local-v1"
    dimension: int = 768
    max_length: int = 512
    pooling: str = "mean"
    query_prefix: str = ""
    normalize: bool = True
    device: str = "cpu"
    batch_size: int = 32
    python: str = sys.executable
    timeout: int = 90

    @classmethod
    def from_env(cls):
        try:
            bge = os.getenv("HAZOP_RAG_MODEL", cls.model) == "BAAI/bge-small-zh-v1.5"
            normalize = os.getenv("HAZOP_RAG_NORMALIZE", "1")
            if normalize not in {"0", "1"}:
                raise ValueError
            return cls(
                path=Path(os.getenv("HAZOP_RAG_MODEL_PATH", str(cls.path))).expanduser().resolve(),
                model=os.getenv("HAZOP_RAG_MODEL", cls.model),
                version=os.getenv("HAZOP_RAG_MODEL_VERSION", "v1.5" if bge else cls.version),
                dimension=int(os.getenv("HAZOP_RAG_DIMENSION", "384" if bge else str(cls.dimension))),
                max_length=int(os.getenv("HAZOP_RAG_MAX_LENGTH", cls.max_length)),
                pooling=os.getenv("HAZOP_RAG_POOLING", "cls" if bge else cls.pooling),
                query_prefix=os.getenv("HAZOP_RAG_QUERY_PREFIX", "为这个句子生成表示以用于检索相关文章：" if bge else ""),
                normalize=normalize == "1", device=os.getenv("HAZOP_RAG_DEVICE", cls.device),
                batch_size=int(os.getenv("HAZOP_RAG_BATCH_SIZE", cls.batch_size)),
                python=os.getenv("HAZOP_RAG_PYTHON", os.getenv("HAZOP_MODEL_PYTHON", sys.executable)),
                timeout=int(os.getenv("HAZOP_RAG_EMBED_TIMEOUT", cls.timeout)),
            )
        except ValueError:
            raise RagError("embedding_config", "Embedding 配置无效。") from None

    def identity(self):
        if (not 1 <= self.dimension <= 4096 or not 32 <= self.max_length <= 512
                or self.pooling not in {"mean", "cls"} or not 1 <= self.batch_size <= 128
                or not 1 <= self.timeout <= 600 or len(self.query_prefix) > 128):
            raise RagError("embedding_config", "Embedding 配置超出支持范围。")
        files = ("config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json",
                 "special_tokens_map.json", "added_tokens.json", "model.safetensors", "pytorch_model.bin")
        digests = {}
        try:
            for name in files:
                path = self.path / name
                if path.is_file():
                    with path.open("rb") as handle:
                        digests[name] = hashlib.file_digest(handle, "sha256").hexdigest()
        except OSError:
            raise RagError("embedding_unavailable", "无法校验本地 Embedding 模型文件。") from None
        if "config.json" not in digests or not ({"model.safetensors", "pytorch_model.bin"} & digests.keys()):
            raise RagError("embedding_unavailable", "缺少已配置的本地 Embedding 模型文件。")
        return {
            "protocol": 1, "model": self.model, "version": self.version, "dimension": self.dimension,
            "max_length": self.max_length, "pooling": self.pooling, "query_prefix": self.query_prefix,
            "normalized": self.normalize, "files": digests,
        }


class LocalEmbedding:
    def __init__(self, config: EmbeddingConfig):
        self.config = config
        self._identity = config.identity()
        self._process = None
        self._executor = None
        self._lock = Lock()

    @property
    def identity(self):
        return self._identity

    def _start(self):
        env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
               "TOKENIZERS_PARALLELISM": "false", "HF_HUB_DISABLE_TELEMETRY": "1"}
        self._process = subprocess.Popen(
            [self.config.python, "-u", str(Path(__file__).with_name("embedding_worker.py")), json.dumps({
                "path": str(self.config.path), "device": self.config.device, **self._identity,
            })],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, encoding="utf-8", env=env,
        )
        self._executor = ThreadPoolExecutor(max_workers=1)
        atexit.register(self.close)

    def _exchange(self, request):
        self._process.stdin.write(request + "\n")
        self._process.stdin.flush()
        # Base64 of at most batch_size * dimension float32 values.
        limit = 8 * self.config.batch_size * self.config.dimension + 512
        line = self._process.stdout.readline(limit)
        return json.loads(line)

    def _close(self):
        if self._process is None:
            return
        self._process.kill()
        self._process.wait()
        self._executor.shutdown()
        self._process.stdin.close()
        self._process.stdout.close()
        self._process = self._executor = None
        atexit.unregister(self.close)

    def close(self):
        with self._lock:
            self._close()

    def _batch(self, texts, query=False):
        deadline = monotonic() + self.config.timeout
        if not self._lock.acquire(timeout=self.config.timeout):
            raise RagError("embedding_timeout", "等待本地 Embedding 模型超时。")
        try:
            try:
                if self._process is None:
                    self._start()
                request = json.dumps({"texts": texts, "query": query}, ensure_ascii=False)
                response = self._executor.submit(self._exchange, request).result(
                    timeout=max(0, deadline - monotonic())
                )
                if response.get("error") == "embedding_input_length":
                    raise RagError("embedding_input_length", "文本超过本地模型的实际输入长度。")
                raw = base64.b64decode(response["vectors"], validate=True)
                result = np.frombuffer(raw, dtype="<f4").reshape((len(texts), self.config.dimension))
                if not np.isfinite(result).all():
                    raise ValueError
                return result
            except TimeoutError:
                self._close()
                raise RagError("embedding_timeout", "本地 Embedding 模型响应超时。") from None
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                self._close()
                raise RagError("embedding_unavailable", "本地 Embedding 模型不可用或向量维度不符。") from None
        finally:
            self._lock.release()

    def encode_documents(self, texts):
        result = np.empty((len(texts), self.config.dimension), dtype=np.float32)
        # Bucketing by length limits padding while preserving the original chunk order.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for offset in range(0, len(order), self.config.batch_size):
            indices = order[offset:offset + self.config.batch_size]
            result[indices] = self._batch([texts[i] for i in indices])
        return result

    def encode_query(self, text):
        return self._batch([text], query=True)[0]
