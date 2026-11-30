"""Retrieval metrics (chunk hit@k / MRR, chapter accuracy) and answer metrics (keyword accuracy, chapter citation,
abstention, token-F1 against the reference answer)."""
from __future__ import annotations

import unicodedata

import numpy as np
from llama_index.core.schema import QueryBundle

from .index import tokens

EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def retrieval(retriever, reranker, qs, ks=(1, 3, 5), final_k=4) -> dict:
    """qs: dicts with question, chapter and optionally node_id."""
    hits = {k: [] for k in ks}
    rr, ch1, chk = [], [], []
    for q in qs:
        cand = retriever.retrieve(q["question"])
        res = reranker.postprocess_nodes(cand, query_bundle=QueryBundle(q["question"])) if reranker else cand
        ids = [n.node.node_id for n in res]
        chs = [n.node.metadata.get("chapter") for n in res]
        ch1.append(bool(chs) and chs[0] == q["chapter"])
        chk.append(q["chapter"] in chs[:final_k])
        if q.get("node_id"):
            for k in ks:
                hits[k].append(q["node_id"] in ids[:k])
            rr.append(1.0 / (ids.index(q["node_id"]) + 1) if q["node_id"] in ids[:10] else 0.0)
    out = {"chapter@1": float(np.mean(ch1)), f"chapter_in_top{final_k}": float(np.mean(chk))}
    if rr:
        out.update({f"hit@{k}": float(np.mean(v)) for k, v in hits.items()})
        out["mrr@10"] = float(np.mean(rr))
    return out


def _norm(s):
    return unicodedata.normalize("NFC", s or "").translate(EN).lower().replace(" ", "")


def keyword_ok(ans, kws) -> bool:
    a = _norm(ans)
    return any(_norm(k) in a for k in kws)


def abstained(ans) -> bool:
    return "উত্তর নেই" in (ans or "")


def token_f1(pred, ref) -> float:
    p, r = tokens(pred or ""), tokens(ref or "")
    if not p or not r:
        return 0.0
    from collections import Counter
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    pr, rc = common / len(p), common / len(r)
    return 2 * pr * rc / (pr + rc)
