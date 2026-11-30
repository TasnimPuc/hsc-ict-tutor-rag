# HSC ICT Tutor Bot (RAG) 📘

![repo health](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/TasnimPuc/hsc-ict-tutor-rag/main/.github/health/badge.json)

Ask an HSC ICT question in Bangla and get an exam-style answer **from your own notes**, with the chapter, file and
page it came from:

> **প্রশ্ন:** NAND গেটকে সার্বজনীন গেট বলা হয় কেন?
> **উত্তর:** শুধু NAND গেট দিয়েই AND, OR, NOT সহ অন্য সব গেট তৈরি করা যায়, তাই … উৎস: অধ্যায় ৩
> *উৎস:* অধ্যায় ৩: সংখ্যা পদ্ধতি ও ডিজিটাল ডিভাইস — notes_ch3.pdf, পৃষ্ঠা ১২

- **Your notes, any format.** PDF (page by page), DOCX, Markdown and TXT. The chapter is read from an "অধ্যায় ৩" /
  "Chapter 3" heading (it carries over to later pages) or from the file name. Without notes, built-in sample notes
  covering all six syllabus chapters are used.
- **LlamaIndex pipeline.** SentenceSplitter at Bangla sentence boundaries (।?!), a VectorStoreIndex on BGE-M3 /
  multilingual-e5 embeddings, a Bangla-aware BM25 (suffix stripping), reciprocal-rank-fusion hybrid, and a
  **BGE-reranker-v2-m3** cross-encoder as a node postprocessor.
- **Measured, not assumed.**
  - Every retriever is scored with and without the reranker: chapter@1, chunk hit@k, MRR.
  - Answers are checked for keyword correctness, chapter citation and abstention ("আমার নোটে এই প্রশ্নের উত্তর নেই"),
    against the same LLM answering closed-book.
  - Hand-written questions cover the sample notes; LLM-written questions come from your own notes.
- **Private by default.** Your notes, and the answers drawn from them, never appear in the report. The index `.pth`
  holds the notes' text, so it is uploaded only with `publish_index=True`.
- **Resume.** Embeddings, generated questions and answers are cached in your GCS bucket (created on first use).

## Run on Kaggle (~25–40 min on one T4)
1. Make a Kaggle dataset `my-ict-notes` with your notes. Name files like `ch1.pdf`, `chapter-2.docx` or
   `অধ্যায়-৩.md`, or put chapter headings inside them.
2. Import `notebooks/kaggle_run.ipynb`, add the dataset as input, and set GPU T4 and Internet On.
3. Optional:
   - **Checkpoints:** add the GCS add-on (Cloud Storage) and keep `project_id`.
   - **Publishing:** add the `HF_TOKEN` secret and set `HF_USER`.
4. Run All. Then download `results_for_github.zip` and unzip it here as `results/`.

## Streamlit demo
```bash
pip install -r requirements.txt
MODEL_ID=HF_USER/hsc-ict-tutor-index streamlit run app/streamlit_app.py    # or MODEL_ID=model (local index)
# LLM: OPENAI_BASE_URL / OPENAI_API_KEY / OPENAI_MODEL, else LLM_MODEL (default Qwen2.5-1.5B-Instruct) locally
```
Notes uploaded in the sidebar are indexed for that session only.

## Index file
- `ict_tutor_index.pth`: chunk texts, metadata (chapter, title, file, page) and fp16 BGE-M3 embeddings, plus the
  names of the reranker and the LLM.

## Results
See **[results/REPORT.md](results/REPORT.md)**: chunks per chapter, the retrieval table and chart, answer quality
(RAG vs closed-book) and examples from the sample notes.

## Local / CI
```bash
python -m pytest -q             # hashed embeddings + scripted LLM: notes/chapters, chunking, BM25, retrieval, pipeline + notebook
python tools/build_notebook.py  # regenerate the Kaggle notebook after editing the code
```
CI: `move_to_.github/workflows/` → move to `.github/workflows/`.

## Models & licences
- `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` (MIT) and `intfloat/multilingual-e5-base` (MIT).
- `Qwen/Qwen2.5-7B-Instruct` (Apache 2.0).
- LlamaIndex (MIT).
- The sample notes are original text written for this repo.

**Limitations**
- Answer quality is bounded by the notes. Scanned PDFs without a text layer need OCR first.
- LLM-written evaluation questions are easier than real exam questions.
