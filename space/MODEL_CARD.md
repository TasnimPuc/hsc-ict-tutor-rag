---
language: [bn]
tags: [rag, retrieval, llamaindex, bge-m3, reranker, education, hsc, ict, bangla]
license: mit
---
# HSC ICT Tutor — retrieval index

`ict_tutor_index.pth` holds the notes the tutor answers from:
- chunk texts and metadata (chapter, chapter title, file, page);
- fp16 BGE-M3 embeddings;
- the names of the reranker and the LLM.

The Streamlit app (GitHub repo) loads it and answers with LlamaIndex hybrid retrieval (BM25 + BGE-M3) →
`BAAI/bge-reranker-v2-m3` → LLM, citing the chapter and page of each source.

This public index is built from the repo's sample notes, which are short original notes following the six chapters of
the HSC ICT syllabus. Personal notes are not published unless `publish_index=True`.
