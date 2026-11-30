"""Streamlit: ask the HSC ICT tutor; answers come from the notes, with chapter / file / page sources.

    MODEL_ID=your-hf-user/hsc-ict-tutor-index streamlit run app/streamlit_app.py      # or MODEL_ID=model (local folder)
    LLM: OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL for an OpenAI-compatible endpoint, else LLM_MODEL locally
You can also upload your own notes (PDF / DOCX / TXT / MD) in the sidebar; they stay in this session only.
"""
import os
import sys
import tempfile
from pathlib import Path

for p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[1]):
    sys.path.insert(0, str(p))

import numpy as np
import streamlit as st
import torch
from llama_index.core.schema import TextNode

from src import index, rag

MODEL_ID = os.environ.get("MODEL_ID", "model")
LLM_MODEL = os.environ.get("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct")
st.set_page_config(page_title="এইচএসসি আইসিটি টিউটর", page_icon="📘", layout="centered")


@st.cache_resource
def base_index():
    f = Path(MODEL_ID) / "ict_tutor_index.pth"
    if not f.exists():
        try:
            from huggingface_hub import hf_hub_download
            f = Path(hf_hub_download(MODEL_ID, "ict_tutor_index.pth"))
        except Exception:
            return None
    return torch.load(f, map_location="cpu", weights_only=False)


@st.cache_resource
def models(dense_model, reranker):
    enc = index.SentenceTransformerEncoder(dense_model)
    sc = index.CrossEncoderScorer(reranker)
    if os.environ.get("OPENAI_BASE_URL") or os.environ.get("OPENAI_API_KEY"):
        from src.llm import OpenAIChat
        llm = OpenAIChat()
    else:
        from src.llm import HFChat
        llm = HFChat(LLM_MODEL, batch=1)
    return enc, sc, llm


def nodes_from(b):
    return [TextNode(id_=i, text=t, metadata=m) for i, t, m in zip(b["ids"], b["texts"], b["metadata"])], b["embeddings"].float().numpy()


st.title("📘 এইচএসসি আইসিটি টিউটর")
st.caption("প্রশ্ন করুন — উত্তর আসবে নোট থেকে, সাথে কোন অধ্যায় ও পৃষ্ঠা থেকে নেওয়া তা দেখাবে।")
b = base_index()
dense_model = b["dense_model"] if b else "BAAI/bge-m3"
enc, scorer, llm = models(dense_model, b["reranker"] if b else "BAAI/bge-reranker-v2-m3")
nodes, E = nodes_from(b) if b else ([], np.zeros((0, 1024), np.float32))

ups = st.sidebar.file_uploader("নিজের নোট যোগ করুন", type=["pdf", "docx", "txt", "md"], accept_multiple_files=True)
if ups:
    from src.config import Config
    from src.notes import load_notes
    with tempfile.TemporaryDirectory() as d:
        for u in ups:
            (Path(d) / u.name).write_bytes(u.getvalue())
        cfg = Config(notes_dirs=[d])
        new = index.chunk(load_notes(cfg), cfg)
    for i, n in enumerate(new):
        n.id_ = f"u{i:05d}"
    if new:
        nodes, E = nodes + new, np.vstack([E, enc([index.text_of(n) for n in new], False)]) if len(E) else enc([index.text_of(n) for n in new], False)
        st.sidebar.success(f"{len(new)}টি অংশ যোগ হয়েছে")
if not nodes:
    st.warning("কোনো নোট নেই — বাম পাশে নোট আপলোড করুন।")
    st.stop()

dense = index.dense_index(nodes, E, enc).as_retriever(similarity_top_k=20)
retr = index.HybridRetriever([index.BM25Retriever(nodes, 20), dense], 20)
bot = rag.TutorBot(retr, index.Rerank(scorer, 4), llm, 4)

if "chat" not in st.session_state:
    st.session_state.chat = []
for m in st.session_state.chat:
    st.chat_message(m["role"]).markdown(m["content"])
q = st.chat_input("যেমন: NAND গেটকে সার্বজনীন গেট বলা হয় কেন?")
if q:
    st.chat_message("user").markdown(q)
    with st.spinner("নোট খুঁজছি…"):
        r = bot.ask([q])[0]
    body = r["answer"] + "\n\n**উৎস:**\n" + "\n".join(f"- {s}" for s in r["sources"])
    st.chat_message("assistant").markdown(body)
    st.session_state.chat += [{"role": "user", "content": q}, {"role": "assistant", "content": body}]
