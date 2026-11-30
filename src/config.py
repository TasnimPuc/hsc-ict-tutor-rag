from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class Config:
    seed: int = 42

    # --- your notes: PDF / DOCX / MD / TXT, chapter from the file name or an "অধ্যায় ৩" / "Chapter 3" heading ---
    notes_dirs: list = field(default_factory=lambda: ["/kaggle/input/my-ict-notes"])
    use_sample_notes: str = "auto"         # "auto" = built-in sample notes only when no notes are found; "always"; "never"
    chunk_words: int = 160                 # LlamaIndex SentenceSplitter, measured in words
    chunk_overlap: int = 30

    # --- retrieval ---
    dense_models: tuple = ("intfloat/multilingual-e5-base", "BAAI/bge-m3")
    reranker: str = "BAAI/bge-reranker-v2-m3"
    hybrid_dense: str = "BAAI/bge-m3"      # dense model fused with BM25 (reciprocal rank fusion)
    top_k: int = 20                        # candidates per retriever before reranking
    final_k: int = 4                       # chunks given to the LLM
    embed_batch: int = 32

    # --- questions for evaluation ---
    synth_questions: int = 120             # LLM-written questions from random chunks of YOUR notes (0 = off)

    # --- answer generation ---
    llm_model: str = "Qwen/Qwen2.5-7B-Instruct"
    llm_4bit: bool = True
    gen_batch: int = 8
    max_new_tokens: int = 320
    publish_index: bool = False            # True = the .pth index (contains your notes' text) is uploaded to the Hub

    # --- outputs ---
    work_dir: str = "/kaggle/working/ict-tutor"
    hub_model_repo: str = ""               # e.g. "your-hf-user/hsc-ict-tutor-index"
    hub_space_repo: str = ""               # e.g. "your-hf-user/hsc-ict-tutor"  (Streamlit Space)
    hf_token_secret: str = "HF_TOKEN"

    # --- caches in your GCS bucket (embeddings, questions, answers) -> resume after a crash ---
    project_id: str = ""
    bucket: str = ""
    bucket_location: str = "US"
    gcs_prefix: str = "ict-tutor"
    run_name: str = "main"
    local_store: str = ""

    def to_dict(self):
        return asdict(self)
