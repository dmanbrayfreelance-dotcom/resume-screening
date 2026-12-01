# PROJECT AUDIT REPORT — Automated Resume-Screening & Candidate Ranking (BERT)

**Audit date:** 2026-12-01 · **Type:** read-only, 10-minute time-boxed verification audit
**Inputs:** `Automated_Resume_Screening_ABSTRACT.pdf`, `Automated_Resume_Screening_IEEE.pdf` (Čeović et al., IEEE Access 2026), `audit-reports/01–09`, `backend/`, `frontend/`, `data/`
**Rule followed:** No code, data, checkpoints or PDFs were changed. Only this file was written. Nothing was trained.

> **Relation to previous audits (01–09):** This audit re-checked their claims against the code. Several earlier conclusions are **overstated** and are corrected below. The main ones: the claim that the BERT/semantic pipeline runs in deployment, the "~0.28 s/resume verified" latency, "27 tests pass in 4.79 s", and calling claim verification "novel research".

---

## A. Executive Summary

The project is a working full-stack screening app: a FastAPI backend, a React/TypeScript frontend, PDF/DOCX/TXT parsing, keyword-taxonomy skill extraction, embedding cosine similarity, a weighted hybrid score, a sorted leaderboard, skill-gap analysis, fairness redaction and multimodal (video/audio) extras.

**However, the research claims in the abstract are not supported by the repository:**

1. **No `bert-base-uncased` for matching.** The configured model is `sentence-transformers/all-MiniLM-L6-v2` (`backend/app/core/config.py:38`). `bert-base-uncased` appears nowhere in the matching code.
2. **The deployed build likely does no neural embedding at all.** `sentence-transformers`, `transformers` and `torch` are **not in `requirements.txt` / `backend/requirements.txt`**. In that case `SemanticEmbeddingEngine` silently falls back to an **MD5/SHA-256 word-hash vector** (`backend/app/services/nlp/matcher.py:57-67, 83-122`). That fallback is lexical, not contextual and not semantic.
3. **No evaluation code exists.** The repo has no F1, MAP, nDCG or P@K computation, no TF-IDF baseline, no Word2Vec baseline, no labelled dataset and no saved results. The grep for `tfidf|word2vec|gensim|f1_score|ndcg|average_precision` matched nothing in `backend/`, `frontend/src/` or `data/`.
4. **The dataset is 2 resumes + 27 JDs**, not 500 resumes + 50 JDs (`data/sample_resumes/` has 2 files; `data/sample_jds/benchmark_25_jds.json` has 25 entries, plus 2 single JD files).
5. **The 89.9 % F1 and 0.45 s/resume figures are unsupported claims.**
6. **The test suite did not finish here.** `pytest backend/tests` hung for more than 170 s (killed by the timeout; it seems to block on Hugging Face model loading/download). So the earlier "27 passed in 4.79 s" could not be reproduced in this environment.

**Overall status:** a functional engineering prototype with good extras, but the experimental core of the abstract is missing. **Partially Ready.**

---

## B. Abstract Compliance Matrix

Status key: **Implemented / Partial / Missing / Unverified**

| # | Abstract requirement | Status | Evidence |
|---|---|---|---|
| 1 | PDF resume processing | **Implemented** | `resume_parser.py:141-177` (PyMuPDF → pdfplumber → pypdf) |
| 2 | DOCX resume processing | **Implemented** | `resume_parser.py:130-132, 179-208` (python-docx + XML zip fallback) |
| 3 | TXT resume processing | **Implemented** | `resume_parser.py:109-139` |
| 4 | Job description input | **Implemented** | `backend/app/api/routes/jobs.py`, `frontend/src/components/CreateJobModal.tsx` |
| 5 | Extraction with **PyPDF2 / pdfminer** | **Partial** | Uses `pypdf` (PyPDF2's successor) and `fitz`. `pdfminer` is not used. PyPDF2/pdfminer are not installed or listed in requirements |
| 6 | **NLTK** preprocessing (URLs, chars, stopwords) | **Partial** | `preprocessor.py:384-400` tries NLTK, then falls back to a hard-coded stopword list. `nltk` is in requirements but **was not installed** in the audit env, so the fallback path ran |
| 7 | BERT tokenizer tokenisation | **Partial** | Happens only implicitly inside sentence-transformers, when that package is installed |
| 8 | Hugging Face **`bert-base-uncased`** | **Missing** | `config.py:38` = `all-MiniLM-L6-v2`. `bert-base-uncased` only appears for *sentiment* (`nlptown/bert-base-multilingual-uncased-sentiment`, `config.py:39`) |
| 9 | Contextual embedding generation | **Partial** | Only if sentence-transformers is installed. The package is **not declared in requirements**, so the default deploy uses the hash fallback (`matcher.py:83-122`) |
| 10 | Cosine similarity score in [0, 1] | **Partial** | `matcher.py:124-129` computes `(dot+1)/2`. That is a rescaled cosine: orthogonal (unrelated) texts score **0.5**, which inflates scores. Output is 0–100 |
| 11 | Ranking driven by BERT cosine | **Partial** | Ranking exists (`analytics.py:67`, `:140`), but it sorts a **hybrid** score: keyword skill overlap + embedding sections + sentiment + prosody + claim credibility (`hybrid_scorer.py:12-16, 72-124`). BERT cosine is a minority input |
| 12 | Flask/Django backend | **Partial (deviation)** | FastAPI (`backend/app/main.py`). Functionally equivalent, but it does not match the abstract's wording |
| 13 | Web interface | **Implemented** | React 18 + Vite + Tailwind (`frontend/src/`) |
| 14 | TF-IDF baseline comparison | **Missing** | No TF-IDF code. The docstring at `matcher.py:48` calls the hash fallback "TF-IDF" but it is not TF-IDF |
| 15 | Word2Vec baseline comparison | **Missing** | No Word2Vec/gensim code or dependency |
| 16 | F1-score 89.9 % | **Unverified (unsupported)** | No labels, no metric code, no logs |
| 17 | 0.45 s per resume | **Unverified** | No benchmark script or log. Earlier audits' "~0.28 s" has no saved artifact |
| 18 | Dataset: 500 resumes / 50 JDs | **Missing** | 2 resumes, 27 JDs in `data/` |
| 19 | (Future) Bias detection | **Implemented** (heuristic) | `backend/app/services/ranking/fairness_audit.py` (pronoun/DOB/grad-year redaction, distribution stats) |
| 20 | (Future) Skill gap analysis | **Implemented** | `matcher.py:172-178, 255-284`, `frontend/src/components/SkillGapChart.tsx` |
| 21 | (Future) OCR for scanned resumes | **Missing** | No pytesseract/OCR anywhere |

**Score (core requirements #1–18):** 4 Implemented, 8 Partial, 4 Missing, 2 Unverified. So **4/18 are fully verified**, and **12/18 are at least partly implemented**. Of the 3 optional enhancements, 2 are implemented.

---

## C. IEEE Base Paper Comparison (Čeović et al., "Multiview Job–Resume Matching…")

| Paper component | Paper | This project | Classification |
|---|---|---|---|
| Dual-encoder BERT | Trainable dual encoder | Frozen pre-trained MiniLM (or hash fallback). Same encoder for both sides | **Simplified** |
| Structured multi-field resume | Multi-field documents | Section segmentation (`resume_parser.py:277-315`): summary/skills/experience/education | **Reproduced (simplified)** |
| Hierarchical Transformer aggregation | Lightweight Transformer over field embeddings | None. Fixed linear weights (`matcher.py:152-217`) | **Omitted** |
| Role-aware precomputed embeddings | Yes | No | **Omitted** |
| Hard-negative contrastive learning | InfoNCE + hard negatives | No training at all | **Omitted** |
| LLM paraphrase augmentation | LLM-generated paraphrase views | None | **Omitted** |
| Multiview alignment loss | Yes | None | **Omitted** |
| Ranking/eval protocol | GroupKFold × 5 seeds; MAP, nDCG@10, P@K; RJDB benchmark | No evaluation protocol | **Omitted** |
| Recruiter-adjustable weights, re-rank API | — | `jobs.py`, `candidates.py:270` re-rank | **Changed / engineering addition** |
| Multimodal video/audio, claim checks, fairness | Text-only | Present (heuristic) | **Added (not in paper)** |

Published paper values (from prior audit `05_experimental_results_comparison.md`. The PDF text extracts with broken spacing, so exact values were **not re-located in the PDF in this audit**): MAP 0.852 / nDCG@10 0.922 / P@1 0.834 on the authors' IT dataset, and MAP 0.892 on RJDB.

**Note:** These are differences from the paper, not abstract violations. The abstract never promised contrastive training. It did promise `bert-base-uncased`, baselines and the F1/latency numbers (section B).

---

## D. Novelty and Enhancements (verified in code)

| Enhancement | Where | In IEEE paper? | Nature | Measured benefit? |
|---|---|---|---|---|
| Skill-gap analysis + recommendations | `matcher.py:255-284`, `skill_extractor.py` | No | Engineering (template-based text) | None measured |
| Fairness redaction & batch drift stats | `ranking/fairness_audit.py` | Future work only | Engineering/heuristic. Not a validated bias metric (no demographic parity/EO on labelled data) | None measured |
| Cross-modal claim verification (speech vs resume) | `multimodal/claim_verifier.py` | No | Rule/regex heuristic. **Unit-tested, not evaluated.** Calling it "novel research" is not supported | None measured |
| Speech prosody / vision telemetry | `multimodal/prosody_vision.py` | No | Heuristic (WPM thresholds 115/165, filler ratio) | None measured |
| Transcript sentiment | `multimodal/sentiment_analyzer.py` | No | Pre-trained classifier + fallback | None measured |
| Whisper transcription | `ingestion/video_transcriber.py` | No | Integration. `whisper` is not installed or listed in requirements, so it uses a fixture fallback | None measured |
| Hybrid explainable scorecard | `ranking/hybrid_scorer.py` | No | Engineering | None measured |
| Mongo + local JSON fallback, CSV/JSON export | `core/database.py`, `reporting/exporter.py` | No | Engineering | N/A |
| React dashboard, rubric editor, leaderboard | `frontend/src/` | No | UI | N/A |

**Verdict on novelty:** None of these is supported as **research** novelty, because no experiment shows any of them improves screening quality. They are real **engineering and scope extensions**. The multimodal claim-verification idea is the most defensible as a novel *system feature*, but it needs evaluation before it can be called a contribution.

**Ethics/validity caution:** Text-only candidates still get scored on `sentiment` (neutral 0.5) and `prosody` defaults (`candidates.py:150-154`), which make up 25 % of default weight. Scoring a candidate's emotion or speaking style is ethically sensitive and should be justified or made opt-in.

---

## E. Results and Performance

| Metric | Our evidence | Source type | IEEE paper | Comparable? |
|---|---|---|---|---|
| F1 | 89.9 % | **Abstract claim only.** No code, data or log | Not reported | No |
| Accuracy / Precision / Recall | None | — | — | — |
| MAP / nDCG / P@K | None | — | 0.852 / 0.922 / 0.834 (published) | No |
| TF-IDF / Word2Vec baseline | None | — | BM25 etc. (published) | No |
| BERT performance | None | — | — | — |
| Latency 0.45 s/resume | Claim only. Prior audit "~0.28 s" has **no saved artifact** | Unverified | — | No (different hardware/pipeline) |
| Memory | None | — | — | — |
| Robustness | Unit tests only. **Suite hung >170 s in this audit and did not finish** | Unverified | — | — |

**You cannot claim better performance than the IEEE paper.** The metrics differ (F1 vs MAP/nDCG), there is no shared dataset or protocol, and the project's own numbers have no evidence behind them. The prior audit's "Latency BETTER than paper (−37.8 %)" row is **invalid**: it compares an unlogged estimate against a value the paper does not report in that form.

---

## F. Missing Features and Issues

**Critical**
1. No evaluation pipeline, labelled dataset, baselines, or saved metrics. F1 89.9 %, 500/50 dataset and TF-IDF/Word2Vec comparison are all unsupported.
2. `bert-base-uncased` is not used. The model is MiniLM.
3. `sentence-transformers`/`torch` are missing from requirements, so a clean install or deploy silently uses the **hash embedding** (`matcher.py:63-67`). The UI/API then report "semantic" scores that are lexical hashes. `embedding_source` is returned (`matcher.py:225-229`) but nothing warns about it.

**High**
4. Cosine is rescaled `(dot+1)/2` (`matcher.py:128`), so unrelated text scores about 50 %. This is misleading for a "0–1 relevance score".
5. **Weight-key mismatch bug:** the JD's `scoring_weights` (`skill_match, experience_match, education_match, semantic_fit`) is passed as `custom_weights` to `hybrid_scorer` (`candidates.py:184`). `weights.update()` adds `education_match`/`semantic_fit` keys that are **never used as components** but **are included in the normalisation sum** (`hybrid_scorer.py:62-70`). The result is that every component's weight gets diluted and scores are compressed. (Static-analysis finding. Not executed.)
6. Text-only candidates are scored with default sentiment/prosody values (`candidates.py:150-154`).
7. The test suite does not complete offline or quickly in an env where sentence-transformers is installed (it hangs on HF Hub access).
8. NLTK, PyPDF2, pdfminer and whisper are not active in practice (fallbacks run instead).

**Medium**
9. No upload size/type limit on `/evaluate` (`candidates.py:95` reads the whole file into memory). There is no auth on any route, including `DELETE /candidates/{id}`.
10. PII (raw resume text, contact info) is persisted in Mongo/JSON fallback with no retention policy.
11. A hard-coded placeholder Mongo URI with sample credentials is in `config.py:31` (not a real secret, but bad practice).
12. No OCR.

**Low**
13. The docstring calls the hash fallback "TF-IDF" (`matcher.py:48`), which is inaccurate.
14. The two `requirements.txt` files duplicate each other.

**Hard-coded or fabricated results:** No fabricated metric values were found in the code. The unsupported numbers live in the abstract, README/audit docs only.

**Unverified within the time limit:** frontend build, live Render/Vercel deploy, end-to-end upload via the UI, fairness module internals, DB fallback behaviour, IEEE numeric values re-checked in the PDF.

---

## G. Recommendations (prioritised, not implemented)

1. **Build the evaluation harness:** a labelled set (even a smaller honest one, e.g. 100–500 synthetic resumes × JDs with relevance labels), `scripts/evaluate.py` computing P/R/F1 at a threshold plus MAP/nDCG@10/P@K, and baselines with TF-IDF (`sklearn.TfidfVectorizer`), averaged Word2Vec and BERT. Save the results as JSON/CSV in the repo.
2. **Use `bert-base-uncased`** (mean-pooled) as the primary or an ablation encoder to match the abstract, and keep MiniLM as a compared variant.
3. Add `sentence-transformers`, `transformers` and `torch` to requirements. Make the hash fallback loud: log a warning and show it in the UI, or fail.
4. Report raw cosine in [0, 1] (clip negatives) instead of `(dot+1)/2`, or justify the rescaling.
5. Fix the weight-key mismatch between the JD rubric and `hybrid_scorer`.
6. Add a pure-BERT ranking mode so the abstract's method can be evaluated on its own.
7. Make tests offline-safe (mock the encoder, set `HF_HUB_OFFLINE=1`) and log timing. Add a latency benchmark script.
8. Either revise the abstract to match the implementation (FastAPI, MiniLM, actual dataset size, measured numbers) or bring the code up to the abstract. **Do not submit 89.9 % / 0.45 s without evidence.**
9. Add upload limits and basic auth, and make the sentiment/prosody components opt-in.

---

## H. Final Verdict

1. **Fully aligned with the abstract?** **No.** The application workflow matches the abstract (parse → embed → cosine → rank → web UI), but the specified model, libraries, dataset, baselines and reported metrics do not.
2. **Missing requirements:** `bert-base-uncased`, the TF-IDF and Word2Vec baselines, the 500-resume/50-JD dataset, evidence for F1 89.9 % and 0.45 s, a Flask/Django backend (FastAPI used instead), pdfminer, and OCR (future item).
3. **Difference from the IEEE paper:** No training. No contrastive, hard-negative, paraphrase or multiview learning. No hierarchical aggregation. No ranking evaluation. This project is a zero-shot pre-trained-embedding plus heuristic hybrid scorer inside a full-stack app, with added multimodal and fairness heuristics.
4. **Enhancements implemented:** skill-gap analysis, fairness redaction/drift stats, cross-modal claim verification, prosody/sentiment telemetry, a hybrid explainable scorecard, adjustable rubric re-ranking, CSV/JSON export, DB fallback and a React dashboard. All are engineering extensions; none has measured benefit.
5. **Are the performance results reliable?** **No.** None is backed by code, data or logs in the repository.
6. **Can we claim better performance than the IEEE paper?** **No.** The metrics are incompatible, there is no shared dataset or protocol, and our own numbers are unverified.
7. **Ready for final-year submission?** **Partially Ready.** It is demonstrable as a software system. It is not defensible as a research/evaluation project until recommendations 1–3 and 8 are addressed.
