"""Figures + results/REPORT.md (aggregate scores; example answers only from the public sample notes)."""
from __future__ import annotations

import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})


def retrieval_plot(ret, path):
    sets = list(dict.fromkeys(ret.questions))
    fig, axs = plt.subplots(1, len(sets), figsize=(5.5 * len(sets), 3.4), squeeze=False)
    for ax, qn in zip(axs[0], sets):
        d = ret[ret.questions == qn]
        names = list(dict.fromkeys(d.retriever))
        x = np.arange(len(names))
        for i, rr in enumerate(["-", "+ rerank"]):
            v = [float(d[(d.retriever == n) & (d.reranker == rr)]["chapter@1"].iloc[0]) for n in names]
            ax.bar(x + (i - 0.5) * 0.38, [100 * a for a in v], 0.38, label="no reranker" if rr == "-" else "+ reranker")
        ax.set_xticks(x, names, rotation=20, ha="right", fontsize=7); ax.set_ylim(0, 105); ax.set_ylabel("chapter@1, %")
        ax.set_title(qn, loc="left", fontsize=8)
    axs[0, 0].legend(frameon=False, fontsize=7)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def build(out: Path, s, chap_tab, ret, ans_tab, examples):
    rep = Path(out) / "report"
    (rep / "figures").mkdir(parents=True, exist_ok=True)
    for f in Path(out, "figures").glob("*.png"):
        shutil.copy(f, rep / "figures" / f.name)
    ex = "\n\n".join(f"**প্রশ্ন:** {r.question}\n\n**RAG:** {r.rag_answer}\n\n*উৎস:* {r.sources}\n\n**Closed-book:** {r.closed_book}"
                     for r in examples.itertuples()) if len(examples) else "_(no sample-note questions in this run)_"
    md = f"""# HSC ICT Tutor Bot (RAG) — results

{s['chunks']} chunks from {'your notes' + (' + the sample notes' if (chap_tab.source == 'sample').any() else '') if s['own_notes'] else 'the built-in sample notes'}.
Runtime {s['runtime_min']} min ({s['device']}).

## Chunks per chapter
{chap_tab.to_markdown(index=False)}

## Retrieval
*chapter@1* = the top passage comes from the right chapter. *hit@k / MRR* (LLM-written questions only) = the exact
source chunk is among the top k.

{ret.round(3).to_markdown(index=False)}

![retrieval](figures/retrieval.png)

## Answers
*answer_correct* = an accepted keyword appears in the answer; *answer_token_f1* = overlap with the reference answer;
*source_chapter_ok* = the first cited passage is from the right chapter; *cited_chapter_ok* = the "উৎস: অধ্যায় N"
line written by the LLM is right; *abstain* = "আমার নোটে এই প্রশ্নের উত্তর নেই".

{ans_tab.round(3).to_markdown(index=False)}

## Examples (sample notes)
{ex}

## Notes
- Answers are generated only from retrieved passages; the source list (chapter, file, page) is taken from the
  retrieved passages themselves, not from the LLM's text.
- Your own notes and their answers are never written into this report.
"""
    (rep / "REPORT.md").write_text(md, encoding="utf-8")
