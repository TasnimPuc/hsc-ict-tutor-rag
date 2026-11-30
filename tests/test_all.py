"""Offline tests with hashed-n-gram embeddings, an overlap reranker and a scripted LLM: notes loading + chapter
detection (MD, TXT with two chapters, DOCX, PDF), chunking, Bangla BM25, retrieval quality on the sample notes,
the full pipeline / notebook (own notes stay out of the report) and the saved index."""
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from src.config import Config

OWN = {
    "ch2_networking.md": "অধ্যায় ২\n\nস্টার টপোলজিতে প্রতিটি কম্পিউটার একটি কেন্দ্রীয় সুইচের সাথে যুক্ত থাকে। কোনো একটি কম্পিউটার নষ্ট হলে "
                         "বাকি নেটওয়ার্ক চলতে থাকে, তবে সুইচ নষ্ট হলে পুরো নেটওয়ার্ক বন্ধ হয়ে যায়। " * 3,
    "mixed.txt": "অধ্যায় ৩ সংখ্যা পদ্ধতি\n\nঅক্টাল সংখ্যা পদ্ধতির ভিত্তি আট এবং এতে শূন্য থেকে সাত পর্যন্ত অঙ্ক ব্যবহৃত হয়। " * 3
                 + "\n\nঅধ্যায় ৬ ডেটাবেজ\n\nকম্পোজিট কী হলো একাধিক ফিল্ড মিলে তৈরি প্রাইমারি কী, যেমন রোল ও শ্রেণি একসাথে। " * 3,
}


def fake_llm_factory():
    from src.llm import FakeLLM

    def fn(txt):
        if txt.startswith("নিচের এইচএসসি"):                               # question generation
            body = txt.split("নোট:\n", 1)[-1]
            w = body.split()
            return json.dumps({"question": " ".join(w[3:9]) + " কী?", "answer": " ".join(w[:20])}, ensure_ascii=False)
        m = re.search(r"\[1\] \(অধ্যা\S*\s*(\S+?):", txt)
        if "নোটের অংশ" in txt:                                            # RAG answer: first passage, then the source line
            first = txt.split("\n", 3)[2] if txt.count("\n") > 2 else txt
            return first[:200] + f"\nউৎস: অধ্যায় {m.group(1) if m else '১'}"
        return "জানি না"                                                  # closed book
    return FakeLLM(fn)


def _cfg(tmp, **kw):
    base = dict(work_dir=str(tmp / "o"), notes_dirs=[str(tmp / "notes")], dense_models=("hash-a", "hash-b"), hybrid_dense="hash-b",
                synth_questions=6, local_store=str(tmp / "bucket"), chunk_words=60, chunk_overlap=10)
    base.update(kw)
    return Config(**base)


def factories():
    from src import index
    return dict(llm_factory=fake_llm_factory, encoder_factory=lambda mid: _named(index.HashEncoder(256 if mid == "hash-a" else 512), mid),
                scorer_factory=index.OverlapScorer)


def _named(e, name):
    e.name = name
    return e


@pytest.fixture
def notes_dir(tmp_path):
    d = tmp_path / "notes"
    d.mkdir()
    for k, v in OWN.items():
        (d / k).write_text(v, encoding="utf-8")
    import docx
    doc = docx.Document()
    doc.add_paragraph("ডিকোডার কোডকে বোধগম্য আউটপুটে রূপান্তর করে এবং এনকোডার উল্টো কাজ করে। " * 4)
    doc.save(d / "chapter-3 devices.docx")
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(d / "html_ch4.pdf"))
    c.drawString(72, 750, "Chapter 4: HTML table tags tr td th are used to build tables in a web page.")
    c.showPage()
    c.drawString(72, 750, "The ol tag makes an ordered list and ul makes an unordered list in HTML pages.")
    c.save()
    return tmp_path


def test_notes_loading_and_chapters(notes_dir):
    from src import index, notes
    cfg = _cfg(notes_dir)
    docs = notes.load_notes(cfg)
    by = {(d.metadata["file"], d.metadata["page"], d.metadata["chapter"]) for d in docs}
    assert ("ch2_networking.md", 1, 2) in by and ("mixed.txt", 1, 3) in by and ("mixed.txt", 1, 6) in by
    assert ("chapter-3 devices.docx", 1, 3) in by and ("html_ch4.pdf", 2, 4) in by       # chapter carries to page 2
    nodes = index.chunk(docs, cfg)
    assert all(len(index.text_of(n).split()) <= 80 for n in nodes) and all("chapter" in n.metadata for n in nodes)
    assert notes.collect(_cfg(notes_dir, notes_dirs=["/none"]))[1] is False                 # falls back to sample notes
    assert index.tokens("নেটওয়ার্কগুলো কম্পিউটারের") == index.tokens("নেটওয়ার্ক কম্পিউটার")


def test_retrieval_on_sample_notes(tmp_path):
    from src import evaluate, index, notes
    from src.sample_notes import QUESTIONS
    cfg = _cfg(tmp_path, notes_dirs=["/none"])
    nodes = index.chunk(notes.collect(cfg)[0], cfg)
    enc = index.HashEncoder()
    vi = index.dense_index(nodes, index.embed_nodes(nodes, enc, tmp_path), enc)
    hy = index.HybridRetriever([index.BM25Retriever(nodes, 10), vi.as_retriever(similarity_top_k=10)], 10)
    qs = [dict(question=q, chapter=c) for q, c, _ in QUESTIONS]
    r = evaluate.retrieval(hy, index.Rerank(index.OverlapScorer(), 4), qs)
    assert r["chapter@1"] >= 0.85 and r["chapter_in_top4"] >= 0.95, r


@pytest.mark.parametrize("mode", ["run", "notebook"])
def test_pipeline(notes_dir, mode):
    cfg = _cfg(notes_dir, use_sample_notes="always")
    if mode == "run":
        from src.pipeline import run
        s = run(cfg, **factories())
    else:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
        from nbsteps import exec_steps
        s = exec_steps(Path(__file__).resolve().parents[1] / "src" / "pipeline.py", cfg, **factories())["result"]
    ret = pd.DataFrame(s["retrieval"])
    assert set(ret.questions) == {"sample notes (hand-written)", "your notes (LLM-written)"} and "hit@1" in ret
    ans = pd.DataFrame(s["answers"]).set_index(["questions", "system"])
    assert ans.loc[("sample notes (hand-written)", "RAG (hybrid + rerank)"), "cited_chapter_ok"] >= 0.8
    assert ans.loc[("sample notes (hand-written)", "LLM closed-book"), "answer_correct"] == 0
    out = Path(cfg.work_dir)
    md = (out / "report" / "REPORT.md").read_text(encoding="utf-8")
    assert "সুইচ নষ্ট" not in md and "কম্পোজিট" not in md                             # own notes never in the report
    import torch
    b = torch.load(out / "model" / "ict_tutor_index.pth", weights_only=False)
    assert len(b["texts"]) == b["embeddings"].shape[0] == s["chunks"] and b["own_notes"] is True
