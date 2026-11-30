"""LlamaIndex pipeline: chunking (SentenceSplitter, Bangla sentence boundaries), dense embeddings (cached in the
bucket), a Bangla-aware BM25 retriever, hybrid reciprocal-rank fusion, and a cross-encoder reranker postprocessor."""
from __future__ import annotations

import hashlib
import logging
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Callable, List, Optional

import numpy as np
from llama_index.core import VectorStoreIndex
from llama_index.core.bridge.pydantic import PrivateAttr
from llama_index.core.embeddings import BaseEmbedding
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.retrievers import BaseRetriever
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle, TextNode

log = logging.getLogger(__name__)
SENT = re.compile(r"[^।?!\n]+[।?!]?")


def chunk(docs, cfg) -> list[TextNode]:
    sp = SentenceSplitter(chunk_size=cfg.chunk_words, chunk_overlap=cfg.chunk_overlap, tokenizer=str.split,
                          paragraph_separator="\n\n", secondary_chunking_regex=r"[^।?!\n]+[।?!]?",
                          chunking_tokenizer_fn=lambda t: [s.strip() + " " for s in SENT.findall(t) if s.strip()])
    for d in docs:                                        # metadata is kept on nodes but not embedded / counted
        d.excluded_embed_metadata_keys = list(d.metadata)
        d.excluded_llm_metadata_keys = list(d.metadata)
    nodes = sp.get_nodes_from_documents(docs)
    for i, n in enumerate(nodes):
        n.id_ = f"c{i:05d}"
        n.excluded_embed_metadata_keys = list(n.metadata)
        n.excluded_llm_metadata_keys = list(n.metadata)
    return nodes


def text_of(n) -> str:
    return n.get_content(metadata_mode=MetadataMode.NONE)


# ------------------------------------------------------------------ dense
class SentenceTransformerEncoder:
    """Real encoder (sentence-transformers). e5 models need 'query: ' / 'passage: ' prefixes."""

    def __init__(self, model_id, device=None, batch=32):
        from sentence_transformers import SentenceTransformer
        import torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = SentenceTransformer(model_id, device=dev, model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else {})
        self.e5 = "e5" in model_id.lower()
        self.batch, self.name = batch, model_id

    def __call__(self, texts, is_query):
        if self.e5:
            texts = [("query: " if is_query else "passage: ") + t for t in texts]
        return np.asarray(self.m.encode(texts, batch_size=self.batch, normalize_embeddings=True, show_progress_bar=False), np.float32)


class HashEncoder:
    """Offline stand-in for tests: hashed character 3-grams, L2-normalised."""

    def __init__(self, dim=512):
        self.dim, self.name = dim, "hash-3gram"

    def __call__(self, texts, is_query):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            t = f"  {unicodedata.normalize('NFC', t.lower())} "
            for j in range(len(t) - 2):
                out[i, int(hashlib.md5(t[j:j + 3].encode()).hexdigest(), 16) % self.dim] += 1
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


class EncoderEmbedding(BaseEmbedding):
    """LlamaIndex embedding wrapper around any `encoder(texts, is_query) -> np.ndarray`."""
    _enc: Any = PrivateAttr()

    def __init__(self, encoder, **kw):
        super().__init__(model_name=getattr(encoder, "name", "encoder"), **kw)
        self._enc = encoder

    def _get_query_embedding(self, query: str) -> List[float]:
        return self._enc([query], True)[0].tolist()

    async def _aget_query_embedding(self, query: str) -> List[float]:
        return self._get_query_embedding(query)

    def _get_text_embedding(self, text: str) -> List[float]:
        return self._enc([text], False)[0].tolist()

    def _get_text_embeddings(self, texts: List[str]) -> List[List[float]]:
        return self._enc(texts, False).tolist()


def embed_nodes(nodes, encoder, out: Path, store=None) -> np.ndarray:
    key = hashlib.sha1((encoder.name + "\x00".join(text_of(n) for n in nodes)).encode()).hexdigest()[:12]
    f = Path(out) / "emb" / f"{encoder.name.replace('/', '_')}_{key}.npy"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and store is not None and store.get(f"emb/{f.name}", f):
        log.info("RESUME: %s embeddings from the bucket", encoder.name)
    if f.exists():
        return np.load(f)
    E = encoder([text_of(n) for n in nodes], False)
    np.save(f, E)
    if store is not None:
        store.put(f, f"emb/{f.name}")
    return E


def dense_index(nodes, E, encoder) -> VectorStoreIndex:
    copies = []
    for n, e in zip(nodes, E):
        c = n.model_copy() if hasattr(n, "model_copy") else n.copy()
        c.embedding = e.tolist()
        copies.append(c)
    return VectorStoreIndex(copies, embed_model=EncoderEmbedding(encoder), show_progress=False)


# ------------------------------------------------------------------ BM25 for Bangla
SUFFIX = sorted(["গুলোর", "গুলো", "গুলি", "দের", "টির", "টি", "টা", "খানা", "রা", "এর", "ের", "কে", "তে"], key=len, reverse=True)
TOK = re.compile(r"[ঀ-৿]+|[a-z0-9]+")


def tokens(text: str) -> list[str]:
    out = []
    for w in TOK.findall(unicodedata.normalize("NFC", text.lower())):
        for s in SUFFIX:
            if w.endswith(s) and len(w) - len(s) >= 2:
                w = w[: -len(s)]
                break
        out.append(w)
    return out


class BM25Retriever(BaseRetriever):
    def __init__(self, nodes, top_k=20, k1=1.5, b=0.75):
        super().__init__()
        self.nodes, self.top_k, self.k1, self.b = nodes, top_k, k1, b
        self.docs = [Counter(tokens(text_of(n))) for n in nodes]
        self.len = np.array([sum(d.values()) for d in self.docs], float)
        self.avg = float(self.len.mean()) if len(self.len) else 1.0
        df = Counter(t for d in self.docs for t in d)
        N = len(self.docs)
        self.idf = {t: math.log(1 + (N - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def _retrieve(self, qb: QueryBundle) -> List[NodeWithScore]:
        q = tokens(qb.query_str)
        s = np.zeros(len(self.nodes))
        for t in set(q):
            if t not in self.idf:
                continue
            tf = np.array([d.get(t, 0) for d in self.docs], float)
            s += self.idf[t] * tf * (self.k1 + 1) / (tf + self.k1 * (1 - self.b + self.b * self.len / self.avg))
        top = np.argsort(-s)[: self.top_k]
        return [NodeWithScore(node=self.nodes[i], score=float(s[i])) for i in top]


class HybridRetriever(BaseRetriever):
    """Reciprocal rank fusion (Cormack et al. 2009) of several retrievers."""

    def __init__(self, retrievers, top_k=20, k=60):
        super().__init__()
        self.rs, self.top_k, self.k = retrievers, top_k, k

    def _retrieve(self, qb: QueryBundle) -> List[NodeWithScore]:
        score, keep = {}, {}
        for r in self.rs:
            for rank, nw in enumerate(r.retrieve(qb)):
                score[nw.node.node_id] = score.get(nw.node.node_id, 0.0) + 1.0 / (self.k + rank + 1)
                keep[nw.node.node_id] = nw.node
        ids = sorted(score, key=score.get, reverse=True)[: self.top_k]
        return [NodeWithScore(node=keep[i], score=score[i]) for i in ids]


# ------------------------------------------------------------------ reranker
class CrossEncoderScorer:
    def __init__(self, model_id, device=None, batch=16):
        from sentence_transformers import CrossEncoder
        import torch
        dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = CrossEncoder(model_id, device=dev, max_length=512, model_kwargs={"torch_dtype": torch.float16} if dev == "cuda" else {})
        self.batch, self.name = batch, model_id

    def __call__(self, query, texts):
        return np.asarray(self.m.predict([(query, t) for t in texts], batch_size=self.batch, show_progress_bar=False), float)


class OverlapScorer:
    """Offline stand-in for tests: token overlap."""
    name = "overlap"

    def __call__(self, query, texts):
        q = set(tokens(query))
        return np.array([len(q & set(tokens(t))) / (len(q) or 1) for t in texts], float)


class Rerank(BaseNodePostprocessor):
    top_n: int = 4
    _scorer: Any = PrivateAttr()

    def __init__(self, scorer: Callable, top_n: int = 4, **kw):
        super().__init__(top_n=top_n, **kw)
        self._scorer = scorer

    @classmethod
    def class_name(cls) -> str:
        return "Rerank"

    def _postprocess_nodes(self, nodes: List[NodeWithScore], query_bundle: Optional[QueryBundle] = None) -> List[NodeWithScore]:
        if not nodes or query_bundle is None:
            return nodes[: self.top_n]
        s = self._scorer(query_bundle.query_str, [text_of(n.node) for n in nodes])
        order = np.argsort(-s)[: self.top_n]
        return [NodeWithScore(node=nodes[i].node, score=float(s[i])) for i in order]
