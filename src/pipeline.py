"""Your HSC ICT notes -> LlamaIndex chunks -> BM25 / dense (e5, BGE-M3) / hybrid retrieval, with and without a
cross-encoder reranker -> Bangla answers with chapter + page citations (vs a closed-book LLM) -> index .pth + report."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from pathlib import Path

import pandas as pd
import torch

from . import evaluate, index, notes, rag, report
from .config import Config
from .sample_notes import CHAPTERS, QUESTIONS

log = logging.getLogger("ict-tutor")


def _hf_token(cfg):
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(cfg.hf_token_secret)
    except Exception:
        return os.environ.get(cfg.hf_token_secret)


def _cached(store, out, name, compute):
    f = Path(out) / "cache" / f"{name}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists() and store is not None:
        store.get(f"cache/{f.name}", f)
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    res = compute()
    f.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    if store is not None:
        store.put(f, f"cache/{f.name}")
    return res


def run(cfg: Config, llm_factory=None, encoder_factory=None, scorer_factory=None) -> dict:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True)
    for noisy in ("httpx", "httpcore", "huggingface_hub", "urllib3", "filelock", "matplotlib", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    out = Path(cfg.work_dir)
    for d_ in ("figures", "model", "report", "tables"):
        (out / d_).mkdir(parents=True, exist_ok=True)
    store = None
    if cfg.project_id or cfg.local_store:
        from .store import make_store
        store = make_store(cfg)

    # %% Notes → chunks | Your notes (PDF / DOCX / MD / TXT) are split into LlamaIndex nodes at Bangla sentence boundaries; every node keeps its chapter, file and page. Without notes the built-in sample notes are used.
    # show: chap_tab
    docs, has_own = notes.collect(cfg)
    nodes = index.chunk(docs, cfg)
    chap_tab = (pd.DataFrame([n.metadata for n in nodes]).groupby(["source", "chapter"]).size().rename("chunks").reset_index()
                .assign(title=lambda d: d.chapter.map(lambda c: CHAPTERS.get(c, "অজানা"))))
    corpus_key = hashlib.sha1("\x00".join(index.text_of(n) for n in nodes).encode()).hexdigest()[:10]

    # %% Evaluation questions | Hand-written questions for the sample notes (gold chapter + answer keywords) and LLM-written questions from random chunks of your notes (gold chunk + chapter), cached in the bucket.
    # show: pd.DataFrame([dict(set=k, questions=len(v)) for k, v in qsets.items()])
    if llm_factory is None:
        from .llm import HFChat
        llm_factory = lambda: HFChat(cfg.llm_model, load_4bit=cfg.llm_4bit, batch=cfg.gen_batch)
    held = {}

    def llm():
        if "m" not in held:
            held["m"] = llm_factory()
        return held["m"]
    qsets = {}
    if any(n.metadata["source"] == "sample" for n in nodes):
        qsets["sample notes (hand-written)"] = [dict(question=q, chapter=c, keywords=k) for q, c, k in QUESTIONS]
    if has_own and cfg.synth_questions:
        qsets["your notes (LLM-written)"] = _cached(store, out, f"questions_{corpus_key}_{cfg.synth_questions}",
                                                    lambda: rag.make_questions(nodes, llm(), cfg.synth_questions, cfg.seed))

    # %% Retrieval comparison | BM25 (Bangla suffix-stripped), multilingual-e5, BGE-M3 and BM25 + BGE-M3 fusion, each with and without the BGE cross-encoder reranker; embeddings cached in the bucket.
    # show: ret.pivot_table(index=["retriever", "reranker"], columns="questions", values="chapter@1").round(3)
    if encoder_factory is None:
        encoder_factory = lambda mid: index.SentenceTransformerEncoder(mid, batch=cfg.embed_batch)
    if scorer_factory is None:
        scorer_factory = lambda: index.CrossEncoderScorer(cfg.reranker)
    retrievers, emb = {"BM25": index.BM25Retriever(nodes, cfg.top_k)}, {}
    for mid in cfg.dense_models:
        enc = encoder_factory(mid)
        emb[mid] = (index.embed_nodes(nodes, enc, out, store), enc)
        retrievers[mid.split("/")[-1]] = index.dense_index(nodes, emb[mid][0], enc).as_retriever(similarity_top_k=cfg.top_k)
    hyb = f"BM25 + {cfg.hybrid_dense.split('/')[-1]} (RRF)"
    retrievers[hyb] = index.HybridRetriever([retrievers["BM25"], retrievers[cfg.hybrid_dense.split("/")[-1]]], cfg.top_k)
    reranker = index.Rerank(scorer_factory(), cfg.final_k)
    rows = []
    for name, r in retrievers.items():
        for rr in (None, reranker):
            for qn, qs in qsets.items():
                rows.append(dict(retriever=name, reranker="+ rerank" if rr else "-", questions=qn,
                                 **evaluate.retrieval(r, rr, qs, final_k=cfg.final_k)))
    ret = pd.DataFrame(rows)
    ret.to_csv(out / "tables" / "retrieval.csv", index=False)
    report.retrieval_plot(ret, out / "figures" / "retrieval.png")

    # %% Answers with citations | Hybrid retrieval + rerank → LLM answers only from the notes and names the chapter; compared with the same LLM answering closed-book. Answers cached in the bucket.
    # show: ans_tab
    bot = rag.TutorBot(retrievers[hyb], reranker, None, cfg.final_k)
    ans_rows, examples = [], []
    for qn, qs in qsets.items():
        questions = [q["question"] for q in qs]
        key = hashlib.sha1(json.dumps([cfg.llm_model, corpus_key, cfg.final_k, questions], ensure_ascii=False).encode()).hexdigest()[:10]

        def compute(questions=questions):
            bot.llm = llm()
            res = bot.ask(questions, cfg.max_new_tokens)
            closed = llm().generate([rag.closed_messages(q) for q in questions], max_new_tokens=cfg.max_new_tokens)
            return dict(rag=res, closed=closed)
        got = _cached(store, out, f"answers_{key}", compute)
        for mode in ("rag", "closed"):
            answers = [x["answer"] for x in got["rag"]] if mode == "rag" else got["closed"]
            r = dict(questions=qn, system="RAG (hybrid + rerank)" if mode == "rag" else "LLM closed-book", n=len(qs),
                     abstain=float(pd.Series([evaluate.abstained(a) for a in answers]).mean()))
            if "keywords" in qs[0]:
                r["answer_correct"] = float(pd.Series([evaluate.keyword_ok(a, q["keywords"]) for a, q in zip(answers, qs)]).mean())
            else:
                r["answer_token_f1"] = float(pd.Series([evaluate.token_f1(a, q["answer"]) for a, q in zip(answers, qs)]).mean())
            if mode == "rag":
                r["source_chapter_ok"] = float(pd.Series([x["chapter"] == q["chapter"] for x, q in zip(got["rag"], qs)]).mean())
                r["cited_chapter_ok"] = float(pd.Series([x["cited"] == q["chapter"] for x, q in zip(got["rag"], qs)]).mean())
            ans_rows.append(r)
        if qn.startswith("sample"):                               # only public sample notes appear in the report
            for x, c in list(zip(got["rag"], got["closed"]))[:6]:
                examples.append(dict(question=x["question"], rag_answer=x["answer"], sources="; ".join(x["sources"][:2]), closed_book=c))
    ans_tab = pd.DataFrame(ans_rows)
    ans_tab.to_csv(out / "tables" / "answers.csv", index=False)
    if "m" in held:
        held["m"].close()

    # %% Export + report | Index as `.pth` (chunks + metadata + BGE-M3 embeddings) for the app, tables, report; the index is published only for the sample notes or with publish_index=True.
    E, enc = emb[cfg.hybrid_dense]
    idx_file = out / "model" / "ict_tutor_index.pth"
    torch.save(dict(texts=[index.text_of(n) for n in nodes], metadata=[n.metadata for n in nodes], ids=[n.node_id for n in nodes],
                    embeddings=torch.from_numpy(E).half(), dense_model=cfg.hybrid_dense, reranker=cfg.reranker,
                    llm=cfg.llm_model, final_k=cfg.final_k, top_k=cfg.top_k, own_notes=has_own), idx_file)
    s = dict(chunks=len(nodes), own_notes=has_own, retrieval=ret.to_dict("records"), answers=ans_tab.to_dict("records"),
             runtime_min=round((time.time() - t0) / 60, 1), device="cuda" if torch.cuda.is_available() else "cpu",
             config=cfg.to_dict())
    (out / "metrics.json").write_text(json.dumps(s, indent=1, default=float), encoding="utf-8")
    report.build(out, s, chap_tab, ret, ans_tab, pd.DataFrame(examples))
    import shutil
    for f in ("retrieval.csv", "answers.csv"):
        shutil.copy(out / "tables" / f, out / "report" / f)
    tok_hf = _hf_token(cfg)
    if tok_hf and (cfg.hub_model_repo or cfg.hub_space_repo):
        from .hub import push_all
        s["hub"] = push_all(cfg, out, tok_hf, include_index=(not has_own) or cfg.publish_index)
    if store is not None:
        store.put_dir(out / "report", f"runs/{cfg.run_name}/report")
        store.put(idx_file, f"runs/{cfg.run_name}/model/{idx_file.name}")
    log.info("DONE in %.1f min", s["runtime_min"])
    return s
