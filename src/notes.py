"""Notes ingestion: PDF (per page), DOCX, Markdown and text files -> LlamaIndex Documents tagged with chapter number,
chapter title, file and page. The chapter comes from an "অধ্যায় ৩" / "Chapter 3" heading inside the text (it carries
over to the following pages) or else from the file name (ch3, chapter-3, অধ্যায়-৩ ...)."""
from __future__ import annotations

import logging
import re
import unicodedata
from pathlib import Path

from .sample_notes import CHAPTERS, NOTES

log = logging.getLogger(__name__)
BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")
HEAD = re.compile("(?:অধ্যা\u09df|অধ্যা\u09af\u09bc|\\bchapter|\\bch)\\s*[-–:.#_]?\\s*([০-৯0-9]{1,2})(?![0-9০-৯])", re.I)
EXT = (".pdf", ".docx", ".md", ".txt")


def chapter_of(text: str):
    m = HEAD.search(unicodedata.normalize("NFC", text or ""))
    if not m:
        return None
    n = int(m.group(1).translate(BN))
    return n if n in CHAPTERS else None


def _pages(p: Path):
    s = p.suffix.lower()
    if s == ".pdf":
        from pypdf import PdfReader
        return [(i + 1, pg.extract_text() or "") for i, pg in enumerate(PdfReader(str(p)).pages)]
    if s == ".docx":
        import docx
        return [(1, "\n\n".join(par.text for par in docx.Document(str(p)).paragraphs))]
    return [(1, p.read_text(encoding="utf-8", errors="ignore"))]


def load_notes(cfg) -> list:
    """-> list of llama_index Documents (one per page / file section) with chapter metadata."""
    from llama_index.core import Document
    docs = []
    for d in cfg.notes_dirs:
        d = Path(d)
        if not d.exists():
            continue
        for p in sorted(x for x in d.rglob("*") if x.suffix.lower() in EXT and x.is_file()):
            file_ch = chapter_of(p.stem.replace("_", " "))
            cur = file_ch
            for page, text in _pages(p):
                text = unicodedata.normalize("NFC", text).strip()
                if not text:
                    continue
                # split at chapter headings inside a page so each part keeps the right chapter
                parts, last = [], 0
                for m in HEAD.finditer(text):
                    if m.start() > last and text[last:m.start()].strip():
                        parts.append((cur, text[last:m.start()]))
                    cur = chapter_of(m.group(0)) or cur
                    last = m.start()
                parts.append((cur, text[last:]))
                for ch, t in parts:
                    if t.strip():
                        docs.append(Document(text=t.strip(), metadata=dict(chapter=ch or 0, chapter_title=CHAPTERS.get(ch, "অজানা অধ্যায়"),
                                                                           file=p.name, page=page, source="own")))
    if docs:
        known = sum(d.metadata["chapter"] > 0 for d in docs)
        log.info("notes: %d sections from your files (%d with a known chapter)", len(docs), known)
    return docs


def sample_docs() -> list:
    from llama_index.core import Document
    return [Document(text=t, metadata=dict(chapter=c, chapter_title=CHAPTERS[c], file=f"sample_notes_ch{c}.md", page=1,
                                           source="sample")) for c, t in NOTES.items()]


def collect(cfg):
    own = load_notes(cfg)
    if cfg.use_sample_notes == "always" or (cfg.use_sample_notes == "auto" and not own):
        if not own:
            log.info("no notes found in %s -> using the built-in sample notes", cfg.notes_dirs)
        return own + sample_docs(), bool(own)
    return own, bool(own)
