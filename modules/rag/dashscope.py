"""DashScope OpenAI-compatible embedding endpoint (Beijing)."""
import os
import time

import numpy as np
import requests

from .documents import RagError


class DashScopeEmbedding:
    identity = {"protocol": 1, "provider": "dashscope-cn", "model": "text-embedding-v3",
                "version": "v3", "dimension": 1024, "normalized": True}

    def __init__(self):
        self.key = os.getenv("DASHSCOPE_API_KEY")
        if not self.key:
            raise RagError("embedding_config", "缺少 DASHSCOPE_API_KEY。")

    def encode_documents(self, texts):
        result = np.empty((len(texts), self.identity["dimension"]), dtype=np.float32)
        for start in range(0, len(texts), 10):
            batch = texts[start:start + 10]
            try:
                for attempt in range(4):
                    response = requests.post("https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings",
                                             headers={"Authorization": f"Bearer {self.key}"},
                                             json={"model": self.identity["model"], "input": batch,
                                                   "dimensions": self.identity["dimension"]},
                                             timeout=90, allow_redirects=False)
                    if response.status_code not in (429, 500, 502, 503, 504) or attempt == 3:
                        break
                    time.sleep(2 ** attempt)
                response.raise_for_status()
                rows = sorted(response.json()["data"], key=lambda r: r["index"])
                if [r["index"] for r in rows] != list(range(len(batch))):
                    raise ValueError
                vectors = np.asarray([r["embedding"] for r in rows], dtype=np.float32)
                if vectors.shape != (len(batch), self.identity["dimension"]):
                    raise ValueError
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                if not np.isfinite(norms).all() or not (norms > 0).all():
                    raise ValueError
                result[start:start + len(batch)] = vectors / norms
            except requests.RequestException as exc:
                status = exc.response.status_code if exc.response is not None else "连接失败"
                raise RagError("embedding_unavailable", f"DashScope 向量请求失败（{status}）。") from None
            except (KeyError, TypeError, ValueError):
                raise RagError("embedding_dimension", "DashScope 返回的向量维度、行号或数值无效。") from None
        return result

    def encode_query(self, text):
        return self.encode_documents([text])[0]
