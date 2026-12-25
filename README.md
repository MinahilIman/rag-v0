# RAG v0 over scholarship documents

Ask a question about scholarship guidelines (Hungary, Japan, Korea). You get an answer with citations, or "I don't know" if the documents don't cover it. No RAG framework.

## Run it
1. Install [uv](https://docs.astral.sh/uv/)
2. Copy `.env.example` to `.env` and add your Gemini API key
3. `uv run ask.py "your question"`

`index.json` (the saved embeddings) is committed, so a fresh clone answers right away. If the documents change, the index is rebuilt automatically, which takes a few minutes.

## How it works
load PDFs → chunk → embed → cosine search (top 5) → answer from those chunks only

Every citation has a source file, chunk id and a short quote. I check that each quote really appears in the retrieved chunk. If none do, the answer becomes "I don't know". This catches made-up quotes, but it cannot tell whether a quote fully proves the answer, so I read the citations myself too.

## Chunk size
800 characters with 150 overlap, the suggested starting point. The overlap helps when a sentence is cut at a chunk boundary. Not tuned yet (Week 6).

## Documents (10 PDFs in `docs/`, downloaded 17 Dec 2026)
All public scholarship guidelines. Some are copies hosted on other sites, as noted.

Stipendium Hungaricum (Hungary), official site:
- masters-call-2027-2028-hungary.pdf: https://stipendiumhungaricum.hu/wp-content/uploads/2026/12/BA_MA_OTM_Call_for_Applications_2027_28.pdf
- PhD_Call_for_Applications_2027_28-hungary.pdf: https://stipendiumhungaricum.hu/wp-content/uploads/2026/12/PhD_Call_for_Applications_2027_28.pdf
- documents-for-undergraduate-hungary.pdf: https://stipendiumhungaricum.hu/wp-content/uploads/2026/12/document-for-applicants-ba-ma-otm_27.pdf
- document-for-applicants-phd_27-hungary.pdf: https://stipendiumhungaricum.hu/wp-content/uploads/2026/12/document-for-applicants-phd_27.pdf
- Checklist_2027-hungary.pdf: https://stipendiumhungaricum.hu/wp-content/uploads/2026/12/Checklist_2027.pdf

MEXT (Japan):
- research-student-embassy-route-mext.pdf: https://www.mh.emb-japan.go.jp/files/101016370.pdf
- university-recommendation-special-mext.pdf: https://www.mext.go.jp/content/20261209-mxt-kotokoku01-000053940_02.pdf
- university-recommendation-mext.pdf: https://www.mext.go.jp/content/20261209-mxt-kotokoku01-000053957_02.pdf

Global Korea Scholarship:
- 2026-GKS-G-Application-Guidelines-English.pdf (graduate, 2026 edition, copy on an Italian government site): https://www.esteri.it/wp-content/uploads/2026/02/2026-GKS-G-Application-Guidelines-English.pdf
- 2027-undergraduate-guidelines-GKS.pdf (copy on a third-party site): https://partiuintercambio.org/wp-content/uploads/2026/09/2027-GKS-U-bolsa-para-graduacao-na-coreia.pdf

## Known limits
- Chunk text does not include the file name, so a question that does not name the scholarship can retrieve chunks from the wrong one.
- Answers come from guidelines that can change. Always check the official site before applying.
-
-
-
## Evaluation (Assignment 6)

20 golden questions, 4 of each type. The 4 must-refuse questions have no
source, so recall@5 is measured on the other 16.

Change from v0 to v1: added BM25 keyword search to vector search, merged with RRF.

| Type        | v0 (vector)  | v1 (hybrid)  |
|-------------|--------------|--------------|
| direct      | 4/4          | 4/4          |
| paraphrase  | 2/4          | 0/4          |
| exact_term  | 3/4          | 4/4          |
| multi_part  | 0/4          | 0/4          |
| **Total**   | **9/16 = 0.56** | **8/16 = 0.50** |

### What happened
- Keyword search fixed one exact-term question (TOPIK exam numbers).
- It lost two paraphrase questions (rent and marks below 80%). My guess is that
  these use different words from the documents, so keyword matching added noise.
- One of those two is partly a limit of my golden set. For "below 80%", v1 found
  an FAQ chunk that also answers it, but I had only marked the other passage.
  I did not change the golden set after seeing the results.
- All multi-part questions failed in both versions. Each time, only one of the two
  needed facts was in the top 5. A likely reason is that one search for two
  things favours one of them.
- With only 16 questions, a difference of one question is too small to say
  v0 is really better.

### What I would try next
Split a multi-part question into two searches and combine the results.
