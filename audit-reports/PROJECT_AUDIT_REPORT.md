# Master End-to-End Project Audit Report

**Project Title:** Automated Resume-Screening and Candidate Ranking System Using BERT-based Contextual Embeddings *(Studio UI: Multimodal Resume Intelligence & Screening Studio)*  
**Audit Mode:** Strictly Read-Only Verification Audit  
**Audit Date:** 2026-12-02  
**Primary Sources Verified:**
- Approved Abstract: [Automated_Resume_Screening_ABSTRACT.pdf](../Automated_Resume_Screening_ABSTRACT.pdf)
- IEEE Base Paper: Čeović et al., *"Multiview Job–Resume Matching With Contrastive Learning and LLM-Based Paraphrase Augmentation"*, *IEEE Access*, Vol. 14, pp. 106601–106614, 2026 (`DOI: 10.1109/ACCESS.2026.3709651`) — [Automated_Resume_Screening_IEEE.pdf](../Automated_Resume_Screening_IEEE.pdf)
- Current Repository Source (`backend/`, `frontend/`, `experiments/`, `data/`, `results/`, `docs/`, `audit-reports/`)

---

## A. Executive Summary

The repository implements an end-to-end full-stack resume-screening and candidate-ranking application built with **FastAPI**, **React 18 + Vite + Tailwind CSS (JavaScript)**, **MongoDB Atlas / LocalJSON fallback**, Hugging Face **`bert-base-uncased`**, **`all-MiniLM-L6-v2`**, and a simplified **Multiview Dual-Encoder** module inspired by Čeović et al. (2026).

### Key Findings
1. **Core Functional Pipeline Is Implemented:** Multi-format resume ingestion (PDF via `PyPDF2 -> pdfminer.six -> PyMuPDF -> pytesseract` OCR, DOCX, TXT), NLTK preprocessing with protected tech-term preservation, `bert-base-uncased` 768-d mean-pooled embeddings, `[0.0, 1.0]` cosine similarity scoring, automatic descending candidate ranking, and 5-baseline / 5-fold GroupKFold evaluation scripts are all implemented in code.
2. **Original Abstract Numbers Were Not Reproduced As Written:** The approved abstract claims **89.9% F1** and **0.45 s/resume**, and names **Flask/Django**. Saved benchmark artifacts in `results/` measure **85.46% ± 4.36% F1** (`0.6801 s/resume` CPU) for zero-shot `bert-base-uncased`, **87.43% ± 2.13% F1** (`0.1013 s/resume`) for `all-MiniLM-L6-v2`, and **82.94% ± 5.09% F1** (`0.7842 s/resume`) for `multiview_full` on the synthetic 500×50 dataset, while the backend uses **FastAPI**. [ABSTRACT_REVISION.md](../docs/ABSTRACT_REVISION.md) transparently documents these differences.
3. **IEEE Base Paper Is Partially/Simplistically Reproduced:** The project implements 4-field resume / 3-field JD decomposition, shared `bert-base-uncased` encoding, a 1-layer 8-head hierarchical Transformer aggregator, learnable field-type embeddings, InfoNCE loss with BM25-mined hard negatives (`k=2`), and MSE paraphrase alignment (`λ=0.5`). However, it **omits** the paper's candidate seniority weighting (`junior/mid/senior`), exponential temporal decay (`γ=0.5`) over work history, offline precomputed embedding fusion (`h_r^pre`), symmetric `r->j` contrastive term + squared hard-negative penalty (`α L_hardneg`), actual LLM (`o4-mini`) paraphrase generation, multi-seed evaluation (5 seeds), Wilcoxon significance tests, and the private IT / public RJDB datasets.
4. **Fresh-Checkout Verification Gaps Detected During Audit:**
   - [audit-reports/PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md) previously contained an unresolved git merge conflict marker (`>>>>>>> d241268...`) and stale `.tsx` references after the JS migration (`7fd6611`). (Resolved by updating this report.)
   - `models/multiview/multiview_best.pt` is git-ignored and **absent** from disk (`Test-Path models` -> `False`), so `EMBEDDING_BACKEND=finetuned` falls back to zero-shot BERT (or `hash_fallback`).
   - `data/sample_videos/sarah_chen_interview_sample.mp4` is git-ignored (`*.mp4`) and **absent** from disk, and the active Python 3.10 environment lacks `motor` and `PyPDF2` while `frontend/node_modules` is not installed. Running `pytest` in the current environment yielded **2 collection errors** (`test_api.py`, `test_config_and_db.py`), **3 failed** (`test_video_transcriber_fixture_fallback`, `test_resume_parser_pdf_pypdf2_and_pdfminer_fallback`, `test_resume_parser_ocr_trigger_when_text_short`), **31 passed**, and **1 skipped** (`test_resume_parser_scanned_pdf_ocr` due to missing Tesseract/Poppler).
   - `data/check_leakage.py` **passed** (`exit 0`: 500 unique SHA-256 resume digests, 0 cross-fold JD leakage).

---

## B. Abstract Compliance Matrix

Verified against [Automated_Resume_Screening_ABSTRACT.pdf](../Automated_Resume_Screening_ABSTRACT.pdf).

| # | Abstract Requirement | Status | Exact Code / Artifact Evidence & Audit Notes |
|---|---|---|---|
| 1 | **PDF, DOCX, and TXT resume processing** | **Implemented** | [resume_parser.py](../backend/app/services/ingestion/resume_parser.py#L119-L250) (`_extract_raw_text`, `_extract_pdf`, `_extract_docx`, UTF-8/Latin-1 TXT); upload validation in [candidates.py](../backend/app/api/routes/candidates.py#L34-L102); samples in `data/dataset/samples/` (`res_0001..0007.{pdf,docx}`, `scanned_demo.pdf`). |
| 2 | **Job description (JD) input** | **Implemented** | [job_profile.py](../backend/app/models/job_profile.py#L44-L108), CRUD routes in [jobs.py](../backend/app/api/routes/jobs.py#L16-L106), UI in [CreateJobModal.jsx](../frontend/src/components/CreateJobModal.jsx) & [JobRubricPage.jsx](../frontend/src/pages/JobRubricPage.jsx), 25 seeded JDs ([seed_25_jds.py](../data/sample_jds/seed_25_jds.py)) + 50 benchmark JDs (`data/dataset/jds.json`). |
| 3 | **PyPDF2 / pdfminer text extraction** | **Implemented** | [resume_parser.py](../backend/app/services/ingestion/resume_parser.py#L149-L196) runs `PyPDF2` primary -> `pdfminer.six` fallback -> `PyMuPDF (fitz)` fallback. Declared in [requirements.txt](../requirements.txt#L22-L24). *(Note: `PyPDF2` was not installed in the audited Python 3.10 runtime, causing 2 unit test failures.)* |
| 4 | **NLTK preprocessing** | **Implemented** | [preprocessor.py](../backend/app/services/nlp/preprocessor.py#L92-L270) cleans URLs/emails/bullets, tokenizes via `nltk.tokenize.word_tokenize`, filters `nltk.corpus.stopwords`, and lemmatizes via `nltk.stem.WordNetLemmatizer` while protecting tech terms (`C++`, `.NET`, `Node.js`, `CI/CD`). Wired into [matcher.py](../backend/app/services/nlp/matcher.py#L240-L365) and [run_baselines.py](../experiments/run_baselines.py#L195-L202). |
| 5 | **Hugging Face `bert-base-uncased` & contextual embeddings** | **Implemented** | [bert_encoder.py](../backend/app/services/nlp/bert_encoder.py#L8-L89) uses `AutoTokenizer` + `AutoModel` (`bert-base-uncased`, 512 tokens, attention-masked mean pooling, L2-normalized 768-d vectors). [matcher.py](../backend/app/services/nlp/matcher.py#L46-L139) supports `EMBEDDING_BACKEND=bert\|minilm\|finetuned` (defaults to `minilm` in [config.py](../backend/app/core/config.py#L42); falls back to `hash_fallback` with logged `WARNING` if models/libs unavailable). |
| 6 | **Cosine similarity scoring between 0 and 1** | **Implemented** | [matcher.py](../backend/app/services/nlp/matcher.py#L212-L219) (`max(0.0, min(1.0, cos))`, returning `0.0` for zero vectors) and `evaluate_pure_semantic` ([matcher.py](../backend/app/services/nlp/matcher.py#L231-L275)). Verified by `test_embedding_engine_properties` and `test_pure_semantic_ranking_mode_returns_zero_to_one` (`PASSED`). |
| 7 | **Automatic candidate ranking** | **Implemented** | [analytics.py](../backend/app/api/routes/analytics.py#L20-L107) sorts descending by `similarity_score` (`mode=base`) or `overall_fit_score` (`mode=hybrid`) and assigns `rank = 1..N`; `/re-rank/{job_id}` in [candidates.py](../backend/app/api/routes/candidates.py#L425-L557); UI in [LeaderboardTable.jsx](../frontend/src/components/LeaderboardTable.jsx). |
| 8 | **Flask/Django backend and web interface** | **Partial (Substituted)** | Implemented with **FastAPI** ([main.py](../backend/app/main.py#L34-L39)) instead of Flask/Django (rationale in [ABSTRACT_REVISION.md](../docs/ABSTRACT_REVISION.md#L31-L36)), paired with a **React 18 + Vite + Tailwind CSS** web interface (`frontend/src/`). *Note: `frontend/node_modules` is not installed in this checkout.* |
| 9 | **TF-IDF and Word2Vec comparisons** | **Implemented** | [run_baselines.py](../experiments/run_baselines.py#L90-L440) evaluates `bm25`, `tfidf_cosine`, `word2vec_cosine` (`gensim` or PyTorch Skip-Gram fallback), `bert_base_uncased`, and `minilm_l6_v2` on identical 5-fold GroupKFold splits; saved in [baselines.json](../results/baselines.json) and [baselines.csv](../results/baselines.csv). |
| 10 | **Claimed F1-score of 89.9%** | **Partial (Not Reproduced at 89.9%)** | Saved 5-fold results in [baselines.json](../results/baselines.json) & [multiview.json](../results/multiview.json) report **85.46% ± 4.36%** (`bert_base_uncased`), **87.43% ± 2.13%** (`minilm_l6_v2`), **87.62% ± 1.60%** (`word2vec_cosine`), and **82.94% ± 5.09%** (`multiview_full`). [ABSTRACT_REVISION.md](../docs/ABSTRACT_REVISION.md#L3-L23) replaces `89.9%` with measured numbers. |
| 11 | **Claimed processing time of 0.45 s/resume** | **Partial (Not Reproduced at 0.45s)** | Saved CPU benchmark in [latency.json](../results/latency.json) measures **0.6801 s/resume** (`bert`), **0.1013 s/resume** (`minilm`), and **0.7842 s/resume** (`finetuned`); batched encoding in [baselines.json](../results/baselines.json) measures **0.6021 s/resume** (`bert`). |
| 12 | **Dataset of 500 anonymized resumes and 50 JDs** | **Implemented** | `data/dataset/resumes/res_0001.txt`..`res_0500.txt` (500 files), `data/dataset/jds.json` (50 JDs across 8 tech roles), `data/labels.csv` (500 labeled pairs), `data/splits/group_kfold_5.json`, generated via [generate_dataset.py](../data/generate_dataset.py). Verified during audit via `python data/check_leakage.py` (`exit 0`, 500 unique SHA-256 digests, 0 JD leakage). |
| 13 | *Optional Future Enhancement:* **OCR for scanned resumes** | **Implemented (Host-Dependent)** | [resume_parser.py](../backend/app/services/ingestion/resume_parser.py#L198-L221) runs `pdf2image` + `pytesseract` when `<50` chars extracted. Requires external Tesseract & Poppler binaries ([OCR_WINDOWS_SETUP.md](../docs/OCR_WINDOWS_SETUP.md)); `test_resume_parser_scanned_pdf_ocr` `SKIPPED` on host without binaries. |
| 14 | *Optional Future Enhancement:* **Bias detection / fairness** | **Implemented** | [fairness_audit.py](../backend/app/services/ranking/fairness_audit.py) + [resume_parser.py](../backend/app/services/ingestion/resume_parser.py#L349-L385) perform PII & demographic-proxy redaction (names, email, phone, location, pronouns, DOB, age, >15yr graduation years), enforce `is_advisory_only=True`, and run batch drift/threshold-sensitivity audits ([FairnessPanel.jsx](../frontend/src/components/FairnessPanel.jsx)). |
| 15 | *Optional Future Enhancement:* **Skill gap analysis** | **Implemented** | [skill_extractor.py](../backend/app/services/nlp/skill_extractor.py) + [matcher.py](../backend/app/services/nlp/matcher.py#L305-L436) + [SkillGapChart.jsx](../frontend/src/components/SkillGapChart.jsx) compute matched/missing required & preferred skills, `coverage_pct`, and category-mapped learning recommendations. |

**Compliance Summary:** Out of **12 core requirements** and **3 optional future enhancements**: **11/15 fully implemented** (including 2 optional enhancements implemented cleanly and 1 host-dependent OCR), and **4/15 partial** (FastAPI instead of Flask/Django; measured F1 and latency differ from original abstract's `89.9%` and `0.45s`; OCR requires host binaries).

---

## C. IEEE Base Paper Comparison

Reference: Čeović et al. (*IEEE Access*, Vol. 14, pp. 106601–106614, 2026) — [Automated_Resume_Screening_IEEE.pdf](../Automated_Resume_Screening_IEEE.pdf).

| Architectural / Methodological Dimension | IEEE Base Paper (Čeović et al., 2026) | Our Project Implementation | Classification |
|---|---|---|---|
| **Dual-Encoder Backbone** | Shared `bert-base-uncased` (512 tokens, mean pooling, 768-d), end-to-end fine-tuned on NVIDIA T4 GPU (`AdamW lr=1e-5`, early stopping up to 10 epochs). | `MultiviewDualEncoder` ([model.py](../backend/app/services/nlp/multiview/model.py#L140-L229)) using `bert-base-uncased` (`max_length=96`, 768-d). Default `--full` caches frozen BERT field embeddings on CPU; `--finetune-backbone` unfreezes `layer.10`, `layer.11`, `pooler` for GPU/Colab ([train_multiview.py](../experiments/train_multiview.py#L347-L457)). | **Simplified** |
| **Structured Resume & JD Input** | Resumes split into **7 sections** (`work_experience`, `education`, `skills`, `projects`, `about_me`, `languages`, `certificates`); JDs as **1 flat text** field. | Resumes split into **4 fields** (`summary`, `skills`, `experience`, `education`) via regex heuristics; JDs split into **3 fields** (`title_desc`, `required_skills`, `responsibilities`) ([model.py](../backend/app/services/nlp/multiview/model.py#L22-L53)). | **Changed / Simplified** |
| **Hierarchical Transformer Aggregation** | 1-layer TransformerEncoder (`nhead=8, d_model=768, dropout=0.1`) over fixed 7 field slots (including empty-field embeddings) + 1D `Linear(H'_r^T)` projection across slots. | `HierarchicalFieldAggregator` ([model.py](../backend/app/services/nlp/multiview/model.py#L55-L138)): 1-layer TransformerEncoder (`nhead=8, d_model=768, dropout=0.1`), masked mean pooling, `Linear(768, 768)`, plus residual skip `0.5 * base_pooled + 0.5 * out`. | **Reproduced (Modified)** |
| **Role-Aware & Temporal Embeddings** | Candidate seniority `r ∈ {junior, mid, senior}` sets manual section weights `w_s(r) = b_s · m_s(r)`; work history uses exponential temporal decay `γ=0.5` over ordered jobs to build offline `h_r^pre`, fused via `h_r^final = h_r^coarse + W_p h_r^pre` during training. | **Omitted.** No candidate seniority indicator, no per-job temporal decay `γ=0.5`, and no offline `h_r^pre` late fusion. Instead, `field_type_emb` (`nn.Embedding(7, 768)`) learns embeddings per section/field type ([model.py](../backend/app/services/nlp/multiview/model.py#L78-L125)). | **Omitted (Substituted with Field-Type Emb)** |
| **Contrastive Loss & Hard Negatives** | Symmetric `j->r` + `r->j` InfoNCE (`τ=0.1`) with 5 positives, 5 curated hard negatives (or RUM on RJDB), 10 random negatives per job, **plus** explicit squared-similarity hard-negative penalty `α L_hardneg`. | One-directional `jd -> resume` InfoNCE (`τ=0.1`) over in-batch positives + `k=2` BM25-mined hard negatives concatenated as extra logits ([model.py](../backend/app/services/nlp/multiview/model.py#L231-L266), [train_multiview.py](../experiments/train_multiview.py#L183-L216)). No `r->j` loss and no `α L_hardneg` squared penalty. | **Simplified** |
| **LLM Paraphrase Augmentation** | OpenAI `o4-mini` with constrained JSON decoding generating full paraphrased resumes (3,960/3,960 on private corpus; 91.9% on RJDB). | Offline rule-based synonym replacement + sentence/skill shuffling ([augmenter.py](../backend/app/services/nlp/multiview/augmenter.py#L15-L99)). *Note: Even when `use_llm=True` and `OPENAI_API_KEY` is set, lines 74–99 only log a message and still execute the deterministic rule-based augmenter.* | **Simplified / Omitted LLM Call** |
| **Multiview Alignment Loss** | `L_total = L_contrast + λ * ||h_r - h_r^para||_2^2` (`λ=0.5`), aligning fused `h_r` with unfused `h_r^para`. | `L_total = L_InfoNCE + λ * F.mse_loss(pos_res_vecs, para_pos_vecs)` (`λ=0.5`) ([model.py](../backend/app/services/nlp/multiview/model.py#L260-L266)). | **Reproduced** |
| **Datasets, Baselines & Statistical Testing** | Private IT dataset (396 JDs, 3,960 resumes, 5 annotators Fleiss' κ=0.74) + RJDB (50k train, 1k dev, 1k test @ 100 cands/job); 5-fold × 5 seeds; Wilcoxon signed-rank test; BM25, InEXIT, DPGNN, ConFit, ConFit v2. | Synthetic template dataset (50 JDs, 500 resumes, 5-fold GroupKFold, **1 seed=42**); baselines: BM25, TF-IDF, Word2Vec Skip-Gram, zero-shot BERT, zero-shot MiniLM ([run_baselines.py](../experiments/run_baselines.py)). No RJDB, no ConFit/DPGNN/InEXIT, no Wilcoxon test. | **Omitted / Substituted** |
| **Published vs Local Metrics** | Private IT: `MAP 0.852 ± 0.058`, `nDCG 0.922 ± 0.062`, `P@1 0.834 ± 0.041`, `P@3 0.811 ± 0.036` (Table 1/3). RJDB: `MAP 0.892 ± 0.042`, `nDCG 0.883 ± 0.038`, `P@1 0.871 ± 0.034` (Table 2). | Synthetic 500×50 `multiview_full` (saved in [multiview.json](../results/multiview.json)): `MAP 0.9834 ± 0.0231`, `nDCG@10 0.9332 ± 0.0262`, `P@1 1.0000`, `P@3 0.9867`, `F1 0.8294 ± 0.0509`. | **Non-Comparable Datasets** |

---

## D. Novelty and Enhancements

All additional capabilities verified in the codebase beyond Čeović et al. (2026) and the base abstract:

| # | Enhancement | In IEEE Paper? | Type (Research vs Engineering/UI) | Implementation Location | Measured / Verified Evidence |
|---|---|---|---|---|---|
| 1 | **Dual Ranking Modes (`Base` vs `Enhanced Hybrid`)** | Base cosine only | **Engineering / Product Design** | [candidates.py](../backend/app/api/routes/candidates.py#L157-L306), [analytics.py](../backend/app/api/routes/analytics.py#L20-L107), [DashboardPage.jsx](../frontend/src/pages/DashboardPage.jsx#L359-L382) | Verified via `test_api_opt_in_multimodal_and_results_endpoint` (inspected) and [demo_walkthrough.md](../docs/demo_walkthrough.md#L75-L96) showing `Base` mode penalizing keyword-stuffed `res_0007.txt` (`0.0000` cosine). |
| 2 | **Multi-Format Extraction + Scanned PDF OCR Cascade** | Text only | **Engineering** | [resume_parser.py](../backend/app/services/ingestion/resume_parser.py#L149-L250) | `PyPDF2 -> pdfminer.six -> PyMuPDF -> pdf2image/pytesseract` (`<50` chars). DOCX fallback `PASSED`; OCR requires external binaries (`SKIPPED` on test host). |
| 3 | **Skill Taxonomy, Alias Normalization & Skill-Gap Recommender** | Not in paper | **Applied NLP Engineering** | [skill_extractor.py](../backend/app/services/nlp/skill_extractor.py), [matcher.py](../backend/app/services/nlp/matcher.py#L305-L436), [SkillGapChart.jsx](../frontend/src/components/SkillGapChart.jsx) | 6-domain taxonomy + alias dictionary, coverage %, missing required/preferred skills, template recommendations; `test_skill_extractor_*` & `test_matcher_*` `PASSED`. |
| 4 | **Fairness Guardrails, PII/Proxy Redaction & Batch Drift Audit** | Future work only | **Applied Responsible-AI Engineering** | [fairness_audit.py](../backend/app/services/ranking/fairness_audit.py), [resume_parser.py](../backend/app/services/ingestion/resume_parser.py#L349-L385), [FairnessPanel.jsx](../frontend/src/components/FairnessPanel.jsx) | Enforces `is_advisory_only=True`; scrubs PII, gender pronouns, DOB/age, >15yr graduation years; monitors spread/thresholds. Saved [enhancements.json](../results/enhancements.json) shows redaction MAP invariance (`0.9643 -> 0.9690`, `\|ΔMAP\|=0.004698`, 500 resumes). |
| 5 | **Opt-In Video Prosody, Acoustic/Visual Telemetry & Sentiment** | Not in paper | **Multimodal Engineering Integration** | [video_transcriber.py](../backend/app/services/ingestion/video_transcriber.py), [prosody_vision.py](../backend/app/services/multimodal/prosody_vision.py), [sentiment_analyzer.py](../backend/app/services/multimodal/sentiment_analyzer.py), [UploadPanel.jsx](../frontend/src/components/UploadPanel.jsx#L167-L212) | Opt-in (`enable_multimodal=False` default) with Ethics Notice; Whisper/faster-whisper ASR, librosa/wave RMS, OpenCV frame variance, BERT/lexicon sentiment. Degrades to heuristic/lexicon fallbacks when libs/media absent. No independent accuracy benchmark on real interview videos. |
| 6 | **Opt-In Cross-Modal Claim Verification** | Not in paper | **Applied Multimodal Feature (Rule-Based)** | [claim_verifier.py](../backend/app/services/multimodal/claim_verifier.py) | Cross-checks spoken transcript skills, tenure years, and leadership titles against resume. Saved [enhancements.json](../results/enhancements.json) reports `P=1.0000`, `R=0.9333`, `F1=0.9655`, `Acc=0.9600` on 25 synthetic transcripts (1 FN on word-number `"seven years"`). |
| 7 | **Configurable Hybrid Rubric & Auto-Renormalization** | Static scoring | **Engineering / UX** | [hybrid_scorer.py](../backend/app/services/ranking/hybrid_scorer.py), [job_profile.py](../backend/app/models/job_profile.py#L6-L42), [JobRubricPage.jsx](../frontend/src/pages/JobRubricPage.jsx) | Unified 7-key `ScoringWeights` (`extra="forbid"`), drops missing multimodal keys for text-only candidates and renormalizes text weights to `1.0`. Verified by `test_hybrid_scorer_*` (`PASSED`). |
| 8 | **Dynamic Results Dashboard & Mode-Aware CSV/JSON Export** | Not in paper | **Full-Stack / UI Engineering** | [exporter.py](../backend/app/services/reporting/exporter.py), [analytics.py](../backend/app/api/routes/analytics.py#L147-L242), [ResultsPanel.jsx](../frontend/src/components/ResultsPanel.jsx) | Live-loads `results/*.json` via `GET /api/analytics/results` (no hardcoded chart numbers); exports mode-aware shortlists. |
| 9 | **Resilient Dual Storage + Upload/Token Security** | Not in paper | **Backend Engineering** | [database.py](../backend/app/core/database.py), [security.py](../backend/app/core/security.py), [candidates.py](../backend/app/api/routes/candidates.py#L55-L102) | Motor Atlas client with `LocalJSONDatabase` fallback, `ADMIN_API_KEY` guard (`X-API-Key`/`Bearer`), extension/MIME/size caps (`10 MB` resume, `100 MB` video). |

**Novelty Assessment:** None of the enhancements constitute novel ML/NLP model architectures or state-of-the-art algorithmic breakthroughs over Čeović et al. (2026); rather, the project's distinction lies in **full-stack applied systems engineering**—extending a text-only dual-encoder retriever into a transparent, bias-guarded, multimodal recruitment studio with opt-in claim verification.

---

## E. Results and Performance

> **Evidence Classification:** All quantitative metrics below come from **saved result files** in `results/` (`baselines.json`, `multiview.json`, `ablation.json`, `enhancements.json`, `latency.json`), **not** freshly re-executed during this 10-minute read-only audit. Published IEEE values come directly from [Automated_Resume_Screening_IEEE.pdf](../Automated_Resume_Screening_IEEE.pdf).

### 1. Saved Benchmark Results (500 Synthetic Resumes × 50 JDs, 5-Fold GroupKFold)

Sources: [baselines.json](../results/baselines.json), [multiview.json](../results/multiview.json), [latency.json](../results/latency.json).

| Model / Method | MAP (mean ± std) | nDCG@10 | P@1 | P@3 | P@5 | Precision | Recall | F1 (thr tuned) | Accuracy | CPU Latency (`s/res`, [latency.json](../results/latency.json)) | Batched Latency (`s/res`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `bm25` (`rank-bm25`) | `0.9245 ± 0.0186` | `0.9888 ± 0.0029` | `1.0000` | `1.0000` | `0.8200` | `0.7580` | `0.9000` | `0.8224 ± 0.0358` | `0.7680` | `0.0108` | `0.0074` |
| `tfidf_cosine` (`sklearn`) | `0.8968 ± 0.0185` | `0.9845 ± 0.0029` | `1.0000` | `1.0000` | `0.7400` | `0.7321` | `1.0000` | `0.8452 ± 0.0106` | `0.7800` | `0.0167` | `0.0098` |
| `word2vec_cosine` (`pytorch_skipgram`) | `0.9902 ± 0.0082` | `0.9940 ± 0.0057` | `1.0000` | `1.0000` | `0.9760` | `0.7800` | `1.0000` | `0.8762 ± 0.0160` | `0.8300` | N/A | `0.1749` |
| `bert_base_uncased` (zero-shot) | `0.9606 ± 0.0104` | `0.9776 ± 0.0178` | `0.9800` | `0.9867` | `0.9440` | `0.8186` | `0.8967` | `0.8546 ± 0.0436` | `0.8180` | `0.6801` | `0.6021` |
| `minilm_l6_v2` (zero-shot) | `0.9808 ± 0.0076` | `0.9879 ± 0.0100` | `1.0000` | `1.0000` | `0.9720` | `0.9177` | `0.8400` | `0.8743 ± 0.0213` | `0.8560` | `0.1013` | `0.1238` |
| `multiview_full` (cached BERT fields + Transformer agg) | `0.9834 ± 0.0231` | `0.9332 ± 0.0262` | `1.0000` | `0.9867` | `0.9800` | `0.9891` | `0.7200` | `0.8294 ± 0.0509` | `0.8260` | `0.7842` | `0.0063` *(cached vecs)* |

### 2. Saved Ablation Study ([ablation.json](../results/ablation.json))

| Variant | MAP (mean ± std) | nDCG@10 | P@1 | P@3 | P@5 | F1 (mean ± std) | Accuracy |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_model` | `0.9834 ± 0.0231` | `0.9332 ± 0.0262` | `1.0000` | `0.9867` | `0.9800` | `0.8294 ± 0.0509` | `0.8260` |
| `minus_alignment_loss` | `0.9819 ± 0.0269` | `0.9287 ± 0.0262` | `0.9800` | `0.9867` | `0.9800` | `0.8163 ± 0.0524` | `0.8140` |
| `minus_hard_negatives` | `0.9892 ± 0.0066` | `0.9346 ± 0.0401` | `1.0000` | `1.0000` | `0.9840` | `0.8185 ± 0.0499` | `0.8160` |
| `minus_hierarchical_agg` | `0.9880 ± 0.0063` | `0.9538 ± 0.0194` | `1.0000` | `1.0000` | `0.9840` | `0.8451 ± 0.0482` | `0.8400` |

**Critical Observation:** On this small synthetic corpus with frozen BERT field vectors, removing hard negatives (`MAP 0.9892`) or removing the Transformer aggregator (`MAP 0.9880`, `F1 0.8451`) actually equals or exceeds `full_model` (`MAP 0.9834`, `F1 0.8294`), and `word2vec_cosine` (`MAP 0.9902`, `F1 0.8762`) beats `multiview_full` on both MAP and F1. Only `minus_alignment_loss` shows consistent degradation across MAP/nDCG/P@1/F1. Furthermore, [latency.json](../results/latency.json) reports `peak_memory_mb` of `0.02–0.04 MB` via `tracemalloc` (Python allocations only, excluding PyTorch C++ model weights).

### 3. Saved Enhancement Evaluations ([enhancements.json](../results/enhancements.json))

- **Fairness PII & Proxy Redaction Invariance (500 resumes × 50 JDs, `bert-base-uncased`):** MAP `0.9643` (before) -> `0.9690` (after), `|ΔMAP| = 0.004698`, `|ΔnDCG@10| = 0.014021`, `|ΔP@1| = 0.0400`, mean similarity shift `0.009227`.
- **Cross-Modal Claim Verification (25 synthetic transcripts):** `TP=14`, `FP=0`, `TN=10`, `FN=1` (`Precision=1.0000`, `Recall=0.9333`, `F1=0.9655`, `Accuracy=0.9600`). Mean credibility `92.87%` (clean) vs `74.30%` (flagged). Missed `claim_24` (`"over seven years"`).

### 4. Published IEEE Paper Results (Strictly Non-Comparable)

From [Automated_Resume_Screening_IEEE.pdf](../Automated_Resume_Screening_IEEE.pdf) Tables 1–3:
- **Authors' Curated IT Dataset (396 JDs, 3,960 resumes, 5×5 CV):**
  - `BM25`: `MAP 0.365 ± 0.015`, `nDCG 0.608 ± 0.013`, `P@1 0.333 ± 0.021`, `P@3 0.301 ± 0.019`
  - `InEXIT`: `MAP 0.597 ± 0.031`, `nDCG 0.737 ± 0.035`, `P@1 0.582 ± 0.038`
  - `DPGNN`: `MAP 0.669 ± 0.010`, `nDCG 0.813 ± 0.006`, `P@1 0.637 ± 0.018`
  - `ConFit`: `MAP 0.780 ± 0.064`, `nDCG 0.879 ± 0.060`, `P@1 0.757 ± 0.026`
  - `ConFit v2`: `MAP 0.800 ± 0.004`, `nDCG 0.885 ± 0.005`, `P@1 0.780 ± 0.003`
  - `Ours (Full)`: `MAP 0.852 ± 0.058`, `nDCG 0.922 ± 0.062`, `P@1 0.834 ± 0.041`, `P@3 0.811 ± 0.036`
- **RJDB Benchmark (1,000 test jobs × 100 candidates):**
  - `Ours`: `MAP 0.892 ± 0.042`, `nDCG 0.883 ± 0.038`, `P@1 0.871 ± 0.034` (vs `BM25` MAP `0.787 ± 0.002`, `ConFit` MAP `0.804 ± 0.039`).

*(Note: [docs/RESULTS.md](../docs/RESULTS.md#L20) reports `0.852 ± 0.012` / `0.922 ± 0.008`, which does not match the SDs printed in IEEE PDF Table 1/Table 3 `± 0.058` / `± 0.062`.)*

**Validity of Comparison:** Comparing our project's numbers (`MAP 0.9834`) directly against the IEEE paper's (`MAP 0.852`) is **scientifically invalid**. Our dataset is a small synthetic template-generated corpus (500 resumes, 10 candidates/JD, 396 vs 50 JDs) where even BM25 achieves `0.9245` MAP (vs `0.365` on the authors' harder real IT dataset), training uses 1 seed with frozen BERT embeddings, and F1/Accuracy are binary threshold metrics absent from the IEEE paper.

---

## F. Missing Features and Issues (Categorized by Severity)

### CRITICAL
1. **Unreproducible / Broken Fresh-Checkout Test & Runtime State (Verified During Audit):**
   - `models/multiview/multiview_best.pt` is git-ignored and absent (`Test-Path models` -> `False`), so `EMBEDDING_BACKEND=finetuned` silently falls back to zero-shot BERT (or `hash_fallback`).
   - `data/sample_videos/sarah_chen_interview_sample.mp4` is git-ignored (`*.mp4`) and absent, causing `test_video_transcriber_fixture_fallback` to **FAIL** in `pytest`.
   - Active Python 3.10 lacks `motor` and `PyPDF2` (causing `test_api.py` and `test_config_and_db.py` collection errors and 2 PDF test failures; **31 passed, 3 failed, 1 skipped, 2 collection errors**), while Python 3.14 lacks `pytest`.
   - `frontend/node_modules` is absent (`npm run build` fails with `'vite' is not recognized`).

### HIGH
2. **Original Abstract Quantitative & Stack Mismatches:** Original approved PDF abstract still states `89.9%` F1, `0.45 s/resume`, and `Flask/Django`, whereas the codebase implements FastAPI and saved results measure `85.46%` BERT F1 / `0.6801 s` CPU latency (and `82.94%` F1 for `multiview_full`).
3. **Omitted Core IEEE Architectural Mechanisms:** Candidate seniority weights (`junior/mid/senior`), exponential temporal decay (`γ=0.5`) over dated work history, offline `h_r^pre` late fusion, symmetric `r->j` contrastive loss + `α L_hardneg`, and actual LLM (`o4-mini`) paraphrase API calls are omitted.
4. **Placeholder LLM Paraphrase Flag in [augmenter.py](../backend/app/services/nlp/multiview/augmenter.py#L74-L99):** `paraphrase_resume_fields(..., use_llm=True)` checks `OPENAI_API_KEY` and logs a message, then executes the exact same rule-based synonym substitution without calling an LLM.
5. **Synthetic Benchmark & Negative Ablation Signal:** Because the 500×50 dataset uses deterministic templates (`seed=42`), `word2vec_cosine` outperforms `multiview_full` (`MAP 0.9902` vs `0.9834`, `F1 0.8762` vs `0.8294`), and `minus_hard_negatives` / `minus_hierarchical_agg` outperform `full_model` in [ablation.json](../results/ablation.json).

### MEDIUM
6. **Stale Documentation / Audit Artifacts:**
   - Prior [audit-reports/PROJECT_AUDIT_REPORT.md](PROJECT_AUDIT_REPORT.md) had an unresolved git merge conflict marker (`>>>>>>> d241268...`) and outdated `.tsx` / `tsconfig.json` claims (resolved by this audit update).
   - [docs/RESULTS.md](../docs/RESULTS.md#L20) misquotes IEEE Table 1 SDs (`± 0.012 / ± 0.008` instead of `± 0.058 / ± 0.062`).
   - [PROJECT_CHECKLIST.md](../PROJECT_CHECKLIST.md#L10) says `backend/requirements.txt` was removed, though commit `d241268` re-added it as a `-r ../requirements.txt` shim.
7. **OCR Host Dependency & Unvalidated Multimodal Audio/Video:** Scanned-PDF OCR (`pytesseract` + `pdf2image`) skips/warns without external Tesseract & Poppler binaries on Windows. Prosody/vision and sentiment modules degrade to heuristics/lexicons when `librosa`/`cv2`/`transformers` or media are absent and have no real-video validation benchmark.
8. **Claim Verifier Word-Number Gap & Security Default:** `claim_verifier.py` misses spelled-out number words (`"over seven years"` -> FN in `claim_24`). `ADMIN_API_KEY` defaults to `""` in `.env.example`/`config.py`, leaving write/DELETE endpoints unauthenticated unless configured.

### LOW
9. **Memory Measurement Scope:** `tracemalloc` in `run_baselines.py`, `train_multiview.py`, and `latency.json` only measures Python object allocations (`0.02–4.91 MB`), not native PyTorch/BERT RSS memory footprint.
10. **Pytest Config Warning:** `pytest.ini` sets `asyncio_default_fixture_loop_scope = function`, emitting a `PytestConfigWarning` on `pytest 7.4.3` / `pytest-asyncio 0.23.2`.

---

## G. Recommendations (Prioritized, Not Implemented)

1. **[P0 — Reproducibility] Provide One-Command Environment & Fixture Bootstrap:** Document and verify a single Python 3.10–3.12 virtualenv setup installing `requirements.txt` + `requirements-ml.txt`, run `python data/sample_videos/generate_fixtures.py` (or commit minimal non-ignored stub fixtures), run `cd frontend && npm install && npm run build`, and generate/host `models/multiview/multiview_best.pt` so all 45 tests and UI build pass cleanly on a fresh checkout.
2. **[P0 — Submission Alignment] Submit Revised Abstract:** Replace `Automated_Resume_Screening_ABSTRACT.pdf` with the measured text in [docs/ABSTRACT_REVISION.md](../docs/ABSTRACT_REVISION.md) (or get advisor sign-off on FastAPI + `85.46%` BERT / `87.43%` MiniLM F1 + `0.1013s` MiniLM / `0.6801s` BERT CPU latency).
3. **[P1 — Experimental Rigor] Run End-to-End GPU Fine-Tuning & Multi-Seed Evaluation:** Execute `experiments/train_colab.ipynb` (`--full --finetune-backbone`) on Colab T4 across 3–5 seeds, report total RSS peak memory (`psutil`/`torch.cuda.max_memory_allocated`), and add a public benchmark split (e.g., RJDB subset) if claiming multiview architectural gains.
4. **[P1 — Code Honesty] Fix `use_llm=True` Path & Minor Doc Errors:** Either implement an actual OpenAI/LLM call when `use_llm=True` in `augmenter.py` or raise `NotImplementedError` so it never silently runs regex synonyms. Correct the IEEE Table 1 SD typo (`± 0.058` / `± 0.062`) in `docs/RESULTS.md` and update `PROJECT_CHECKLIST.md` regarding `backend/requirements.txt`.
5. **[P2 — Robustness & Security] Extend Claim Verifier & Production Auth:** Add word-to-number normalization (e.g., `"seven"` -> `7`) in `skill_extractor.py`/`claim_verifier.py` and require `ADMIN_API_KEY` when `DEBUG=False` in production deployments.

---

## H. Final Verdict

1. **Is our project fully aligned with the abstract?**  
   **Partially.** All functional components (PDF/DOCX/TXT ingestion via PyPDF2/pdfminer, NLTK preprocessing, `bert-base-uncased` embeddings, 0–1 cosine similarity, automatic ranking, 500×50 dataset, TF-IDF/Word2Vec baselines, plus OCR, bias/fairness, and skill-gap enhancements) exist in code. However, the backend uses **FastAPI** instead of Flask/Django, and the abstract's **89.9% F1** and **0.45 s/resume** figures are **not reproduced** (`85.46%` F1 and `0.6801 s` CPU for `bert-base-uncased`; `87.43%` F1 and `0.1013 s` for `all-MiniLM-L6-v2`).

2. **What requirements are missing?**  
   From the abstract: exact reproduction of `89.9%` F1 and `0.45 s` CPU latency on `bert-base-uncased`, and Flask/Django (intentionally replaced by FastAPI). From the current repository checkout state: pre-generated `models/multiview/multiview_best.pt`, `data/sample_videos/sarah_chen_interview_sample.mp4`, installed `frontend/node_modules`, Tesseract/Poppler host binaries for OCR, and a unified Python environment containing both `motor`/`PyPDF2` and `pytest`.

3. **How is our project different from the IEEE paper?**  
   We implement a **simplified CPU-friendly adaptation** (4 resume fields / 3 JD fields, `max_length=96`, frozen cached BERT fields by default, learnable field-type embeddings instead of candidate seniority `w_s(r)` + temporal decay `γ=0.5` + `h_r^pre` fusion, BM25 `k=2` hard negatives without `α L_hardneg` or `r->j` loss, rule-based paraphrasing instead of `o4-mini`, and a 500×50 synthetic template dataset instead of 3,960 real IT resumes and RJDB), while wrapping the ranker inside a **full-stack FastAPI + React studio** with hybrid scoring, skill-gap analysis, PII/proxy fairness redaction, and opt-in video/claim analysis.

4. **What new enhancements have we implemented?**  
   Nine verified additions: (1) Base vs Hybrid dual ranking modes, (2) 4-stage PDF/DOCX/TXT + OCR extraction cascade, (3) 6-domain skill taxonomy & skill-gap recommender, (4) PII/demographic-proxy fairness redaction + batch drift audit, (5) opt-in Whisper/prosody/sentiment video pipeline, (6) opt-in cross-modal claim verifier, (7) configurable 7-weight rubric with text-only auto-renormalization, (8) mode-aware CSV/JSON export + dynamic `ResultsPanel`, and (9) MongoDB Atlas / LocalJSON fallback + `ADMIN_API_KEY` + upload guards.

5. **Are our performance results reliable?**  
   **Partially reliable, with strict caveats.** The evaluation code (`experiments/metrics.py`, `run_baselines.py`, `train_multiview.py`, `eval_enhancements.py`) uses proper 5-fold GroupKFold splits with verified zero JD/resume leakage (`data/check_leakage.py` passed) and train-only F1 threshold tuning. However, the dataset is synthetic/template-based (`seed=42`, causing `word2vec_cosine` to beat `multiview_full` and ablations without hierarchical agg/hard negatives to beat `full_model`), `tracemalloc` memory numbers omit C++ model RAM, and none of the saved `results/*.json` runs were re-executed during this 10-minute audit.

6. **Can we claim better performance than the IEEE paper?**  
   **No.** Comparing our `0.9834` MAP on 500 synthetic resumes against Čeović et al.'s `0.852` MAP on 3,960 real IT resumes (or `0.892` on RJDB) is **completely invalid** due to different datasets, corpus difficulty (`BM25` scores `0.9245` on our corpus vs `0.365` on theirs), candidate pool sizes, seeds, and fine-tuning setups.

7. **Is our project ready for final-year submission?**  
   See Post-Correction Verification Update below.

---

## I. Post-Correction Verification Update (2026-12-02)

All five priority remediation items have been applied and re-verified without retraining or fabricating multiview results:

1. **Default Strict `bert-base-uncased` Backend ([config.py](../backend/app/core/config.py), [matcher.py](../backend/app/services/nlp/matcher.py), [health.py](../backend/app/api/routes/health.py), [.env.example](../.env.example)):** `EMBEDDING_BACKEND` now defaults to `"bert"` (768-d mean-pooled L2-normalized) and `ALLOW_EMBEDDING_FALLBACK` defaults to `False`. Silent downgrade to deterministic hash embeddings is blocked with `RuntimeError` unless explicitly enabled.
2. **Removed Misleading Defaults & Fake LLM Fallthrough ([augmenter.py](../backend/app/services/nlp/multiview/augmenter.py), [fairness_audit.py](../backend/app/services/ranking/fairness_audit.py), [sentiment_analyzer.py](../backend/app/services/multimodal/sentiment_analyzer.py), [candidates.py](../backend/app/api/routes/candidates.py), [CandidateDrawer.jsx](../frontend/src/components/CandidateDrawer.jsx)):** `use_llm=True` raises `NotImplementedError`; text-only fairness views report `{"analysis_mode": "text_only"}` instead of placeholder WPM/confidence numbers; `CandidateDrawer.jsx` displays `"Evaluation Data Unavailable"` when evaluation data is missing; `rerank_candidates` reads stored sentiment probabilities rather than `0.5/0.25/0.25`.
3. **Multiview Transformer Status ([train_multiview.py](../experiments/train_multiview.py), [results/multiview.json](../results/multiview.json), [results/latency.json](../results/latency.json)):** Not retrained; preserved strictly as an optional experimental module whose saved metrics (`MAP 0.9834`, `F1 82.94%`) are marked **UNVERIFIED** because `models/multiview/multiview_best.pt` is absent. Hard-negative padding with positive resume IDs in `train_multiview.py` was fixed.
4. **Reproduced Baselines & Latency ([run_baselines.py](../experiments/run_baselines.py), [benchmark_latency.py](../experiments/benchmark_latency.py)):** Executed 5-fold GroupKFold benchmarks on CPU with locally cached `bert-base-uncased`:
   - `bert_base_uncased`: `F1 = 0.8546 ± 0.0436`, `MAP = 0.9606 ± 0.0104`, `Accuracy = 0.8180`, `0.7964 s/resume` single-resume latency (`0.6267 s/resume` fold eval).
   - `minilm_l6_v2`: `F1 = 0.8743 ± 0.0213`, `MAP = 0.9808 ± 0.0076`, `0.2161 s/resume` single-resume (`0.0861 s/resume` fold eval).
   - `tfidf_cosine`: `F1 = 0.8440 ± 0.0094`, `MAP = 0.8972 ± 0.0195`, `0.0165 s/resume`.
   - `word2vec_cosine` (`pytorch_skipgram`): `F1 = 0.8641 ± 0.0308`, `MAP = 0.9906 ± 0.0087`, `0.1693 s/resume` fold eval.
   - `bm25`: `F1 = 0.8231 ± 0.0358`, `MAP = 0.9214 ± 0.0153`, `0.0100 s/resume`.
5. **Dependencies, Fixtures, Tests & Frontend Build:** Unified `requirements.txt` (`pytest>=8.0.0,<9.0.0`, `pytest-asyncio>=0.23.5,<1.0.0`), installed `frontend/node_modules`, downloaded NLTK corpora, generated sample video/audio fixtures, verified `data/check_leakage.py` (`0` duplicates, `0` JD overlap), verified `frontend` Vite production build, and passed the live PDF/DOCX/TXT -> `bert-base-uncased` -> ranking E2E check (`Automated_Resume_Screening_ABSTRACT.pdf` remains unmodified; revised claims documented in [docs/ABSTRACT_REVISION.md](../docs/ABSTRACT_REVISION.md)).
