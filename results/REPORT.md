# HSC ICT Tutor Bot (RAG) — results

16 chunks from the built-in sample notes.
Runtime 0.9 min (cuda).

## Chunks per chapter
| source   |   chapter |   chunks | title                                     |
|:---------|----------:|---------:|:------------------------------------------|
| sample   |         1 |        2 | তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত |
| sample   |         2 |        3 | কমিউনিকেশন সিস্টেমস ও নেটওয়ার্কিং              |
| sample   |         3 |        3 | সংখ্যা পদ্ধতি ও ডিজিটাল ডিভাইস               |
| sample   |         4 |        3 | ওয়েব ডিজাইন পরিচিতি এবং HTML              |
| sample   |         5 |        3 | প্রোগ্রামিং ভাষা                               |
| sample   |         6 |        2 | ডেটাবেজ ম্যানেজমেন্ট সিস্টেম                   |

## Retrieval
*chapter@1* = the top passage comes from the right chapter. *hit@k / MRR* (LLM-written questions only) = the exact
source chunk is among the top k.

| retriever            | reranker   | questions                   |   chapter@1 |   chapter_in_top4 |
|:---------------------|:-----------|:----------------------------|------------:|------------------:|
| BM25                 | -          | sample notes (hand-written) |       0.944 |             1     |
| BM25                 | + rerank   | sample notes (hand-written) |       1     |             1     |
| multilingual-e5-base | -          | sample notes (hand-written) |       0.944 |             0.972 |
| multilingual-e5-base | + rerank   | sample notes (hand-written) |       1     |             1     |
| bge-m3               | -          | sample notes (hand-written) |       0.917 |             0.972 |
| bge-m3               | + rerank   | sample notes (hand-written) |       1     |             1     |
| BM25 + bge-m3 (RRF)  | -          | sample notes (hand-written) |       0.944 |             1     |
| BM25 + bge-m3 (RRF)  | + rerank   | sample notes (hand-written) |       1     |             1     |

![retrieval](figures/retrieval.png)

## Answers
*answer_correct* = an accepted keyword appears in the answer; *answer_token_f1* = overlap with the reference answer;
*source_chapter_ok* = the first cited passage is from the right chapter; *cited_chapter_ok* = the "উৎস: অধ্যায় N"
line written by the LLM is right; *abstain* = "আমার নোটে এই প্রশ্নের উত্তর নেই".

| questions                   | system                |   n |   abstain |   answer_correct |   source_chapter_ok |   cited_chapter_ok |
|:----------------------------|:----------------------|----:|----------:|-----------------:|--------------------:|-------------------:|
| sample notes (hand-written) | RAG (hybrid + rerank) |  36 |         0 |            1     |                   1 |              0.861 |
| sample notes (hand-written) | LLM closed-book       |  36 |         0 |            0.222 |                 nan |            nan     |

## Examples (sample notes)
**প্রশ্ন:** বিশ্বগ্রাম শব্দটি কে জনপ্রিয় করেন?

**RAG:** মার্শাল ম্যাকলুহান ষাটের দশকে বিশ্বগ্রাম শব্দটি জনপ্রিয় করেন।

*উৎস:* অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১; অধ্যায় ৩: সংখ্যা পদ্ধতি ও ডিজিটাল ডিভাইস — sample_notes_ch3.md, পৃষ্ঠা ১

**Closed-book:** বিশ্বগ্রাম শব্দটি ব্র্যাড ডারউইন দ্যাখো। তিনি এটি ব্যবহার করেন।

**প্রশ্ন:** ক্রায়োসার্জারিতে সাধারণত কী ব্যবহার করা হয়?

**RAG:** ক্রায়োসার্জারিতে সাধারণত তরল নাইট্রোজেন ব্যবহার করা হয়।

*উৎস:* অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১; অধ্যায় ৩: সংখ্যা পদ্ধতি ও ডিজিটাল ডিভাইস — sample_notes_ch3.md, পৃষ্ঠা ১

**Closed-book:** ক্রায়োসার্জারিতে সাধারণত নেড়ে ফিরিয়ে দেওয়া হয়। এটি দাঁত, গলা ও মুখের খুপ চাইলেবাজার অংশগুলো নেড়ে ফিরিয়ে দেয়। এটি খুব গরম করে দেয় এবং অস্থমার বা অন্যান্য প্রবাহ বন্ধ করে দেয়।

**প্রশ্ন:** কৃত্রিম বুদ্ধিমত্তা শব্দটি প্রথম কে ব্যবহার করেন?

**RAG:** কৃত্রিম বুদ্ধিমত্তা (Artificial Intelligence) শব্দটি প্রথম ব্যবহার করেন জন ম্যাকার্থি। উৎস: অধ্যায় ১।

*উৎস:* অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১; অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১

**Closed-book:** কৃত্রিম বুদ্ধিমত্তা শব্দটি ১৯৫৬ সালে ডেভিড হার্টলি এবং জেমস টার্নার দ্঵ারা ব্যবহার করা হয়।

**প্রশ্ন:** এক ন্যানোমিটার কত মিটার?

**RAG:** এক ন্যানোমিটার হলো এক মিটারের একশো কোটি ভাগের এক ভাগ। অর্থাৎ, 1 ন্যানোমিটার = 1/100,000,000 মিটার।

উৎস: অধ্যায় ১

*উৎস:* অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১; অধ্যায় ৩: সংখ্যা পদ্ধতি ও ডিজিটাল ডিভাইস — sample_notes_ch3.md, পৃষ্ঠা ১

**Closed-book:** এক ন্যানোমিটার হল ১ বিলিয়নাংশ মিটার। বা আমরা বলতে পারি এক ন্যানোমিটার = ০.০০০০০০১ মিটার।

**প্রশ্ন:** বায়োমেট্রিক্সে কোন কোন বৈশিষ্ট্য ব্যবহৃত হয়?

**RAG:** বায়োমেট্রিক্সে আঙুলের ছাপ, মুখমণ্ডল, চোখের আইরিস, হাতের রেখা, কণ্ঠস্বর এবং স্বাক্ষর ব্যবহৃত হয়। উৎস: অধ্যায় ১

*উৎস:* অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১; অধ্যায় ৫: প্রোগ্রামিং ভাষা — sample_notes_ch5.md, পৃষ্ঠা ১

**Closed-book:** বায়োমেট্রিক্সে লিনিয়ার রিগression, ক্লাসিফিকেশন এবং প্রিডিকশন বৈশিষ্ট্য ব্যবহার করা হয়।

**প্রশ্ন:** ভার্চুয়াল রিয়েলিটির অভিজ্ঞতা পেতে কোন যন্ত্র ব্যবহৃত হয়?

**RAG:** ভার্চুয়াল রিয়েলিটির অভিজ্ঞতা পেতে হেড মাউন্টেড ডিসপ্লে এবং ডেটা গ্লাভস ইত্যাদি যন্ত্র ব্যবহৃত হয়। উৎস: অধ্যায় ১

*উৎস:* অধ্যায় ১: তথ্য ও যোগাযোগ প্রযুক্তি: বিশ্ব ও বাংলাদেশ প্রেক্ষিত — sample_notes_ch1.md, পৃষ্ঠা ১; অধ্যায় ২: কমিউনিকেশন সিস্টেমস ও নেটওয়ার্কিং — sample_notes_ch2.md, পৃষ্ঠা ১

**Closed-book:** ভার্চুয়াল রিয়েলিটির জন্য হাইডেনটি ও হোলোডেনটি যন্ত্র ব্যবহার করা হয়।

## Notes
- Answers are generated only from retrieved passages; the source list (chapter, file, page) is taken from the
  retrieved passages themselves, not from the LLM's text.
- Your own notes and their answers are never written into this report.
