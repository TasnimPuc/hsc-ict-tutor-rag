"""The tutor bot: retrieve -> rerank -> answer in Bangla from the notes only, with the chapter / file / page of every
passage used; plus LLM-written evaluation questions from your own notes."""
from __future__ import annotations

import json
import random
import re
import unicodedata

from llama_index.core.schema import QueryBundle

from .index import text_of
from .sample_notes import CHAPTERS

BN = str.maketrans("0123456789", "০১২৩৪৫৬৭৮৯")
EN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
SYSTEM = ("তুমি একজন অভিজ্ঞ এইচএসসি আইসিটি শিক্ষক। শিক্ষার্থীর প্রশ্নের উত্তর দাও শুধু নিচে দেওয়া নোটের অংশগুলো থেকে। "
          "উত্তর হবে শুদ্ধ, সহজ বাংলায়, পরীক্ষার খাতায় লেখার মতো দুই থেকে পাঁচ বাক্যে। নোটে উত্তর না থাকলে স্পষ্ট বলো: "
          "\"আমার নোটে এই প্রশ্নের উত্তর নেই।\" নিজে থেকে তথ্য বানাবে না। উত্তরের শেষ লাইনে লিখবে: উৎস: অধ্যায় <নম্বর>")
CLOSED = ("তুমি একজন অভিজ্ঞ এইচএসসি আইসিটি শিক্ষক। শিক্ষার্থীর প্রশ্নের উত্তর শুদ্ধ, সহজ বাংলায় দুই থেকে পাঁচ বাক্যে দাও।")


def label(n) -> str:
    m = n.metadata
    ch = m.get("chapter", 0)
    head = f"অধ্যায় {str(ch).translate(BN)}: {m.get('chapter_title', '')}" if ch else "অজানা অধ্যায়"
    return f"{head} — {m.get('file', '')}, পৃষ্ঠা {str(m.get('page', 1)).translate(BN)}"


def messages(question, nodes):
    ctx = "\n\n".join(f"[{i + 1}] ({label(n)})\n{text_of(n)}" for i, n in enumerate(nodes))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"নোটের অংশ:\n{ctx}\n\nপ্রশ্ন: {question}"}]


def closed_messages(question):
    return [{"role": "system", "content": CLOSED}, {"role": "user", "content": question}]


ADH = "অধ্যা(?:\u09df|\u09af\u09bc)"


def cited_chapter(answer: str):
    a = unicodedata.normalize("NFC", answer or "")
    m = re.search("উৎস\\s*[:：]?\\s*" + ADH + "\\s*([০-৯0-9]+)", a) or re.search(ADH + "\\s*([০-৯0-9]+)", a)
    return int(m.group(1).translate(EN)) if m else None


class TutorBot:
    def __init__(self, retriever, reranker, llm, final_k=4):
        self.r, self.rr, self.llm, self.k = retriever, reranker, llm, final_k

    def contexts(self, questions):
        out = []
        for q in questions:
            cand = self.r.retrieve(q)
            out.append([nw.node for nw in (self.rr.postprocess_nodes(cand, query_bundle=QueryBundle(q)) if self.rr else cand)][: self.k])
        return out

    def ask(self, questions, max_new_tokens=320):
        ctxs = self.contexts(questions)
        answers = self.llm.generate([messages(q, c) for q, c in zip(questions, ctxs)], max_new_tokens=max_new_tokens)
        return [dict(question=q, answer=a.strip(), chapter=(c[0].metadata.get("chapter") if c else None),
                     cited=cited_chapter(a), sources=[label(n) for n in c]) for q, a, c in zip(questions, answers, ctxs)]


QGEN = ("নিচের এইচএসসি আইসিটি নোটের অংশ পড়ে এমন একটি প্রশ্ন বানাও যার উত্তর এই অংশেই আছে, শিক্ষার্থী যেভাবে জিজ্ঞেস করে "
        "সেভাবে (হুবহু বাক্য কপি না করে)। শুধু JSON দাও: {\"question\": \"...\", \"answer\": \"...\"}\n\nনোট:\n")


def make_questions(nodes, llm, n, seed=42, max_new_tokens=200):
    """LLM-written questions from random chunks of your own notes; gold = that chunk (and its chapter)."""
    pool = [x for x in nodes if x.metadata.get("source") == "own" and len(text_of(x).split()) >= 25]
    rnd = random.Random(seed)
    pick = rnd.sample(pool, min(n, len(pool)))
    outs = llm.generate([[{"role": "user", "content": QGEN + text_of(x)}] for x in pick], max_new_tokens=max_new_tokens)
    qs = []
    for x, o in zip(pick, outs):
        m = re.search(r"\{.*\}", o or "", re.S)
        try:
            j = json.loads(m.group()) if m else {}
        except json.JSONDecodeError:
            j = {}
        q = (j.get("question") or "").strip()
        if len(q) >= 8 and q not in text_of(x):
            qs.append(dict(question=q, answer=(j.get("answer") or "").strip(), node_id=x.node_id,
                           chapter=x.metadata.get("chapter", 0)))
    return qs


def chapter_name(c):
    return CHAPTERS.get(c, "অজানা")
