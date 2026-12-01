# Project Completion Checklist — Resume Screening Major Project

Living checklist tracking every task across Phases 0–8. Boxes are ticked (`[x]`) only after direct verification, with evidence recorded inline.

---

## PHASE 0 — Setup & Checklist Creation
- [x] Read audit reports (`audit-reports/01–09_*.md`; note `PROJECT_AUDIT_REPORT.md` not present in repo), both PDFs (`Automated_Resume_Screening_ABSTRACT.pdf`, `Automated_Resume_Screening_IEEE.pdf`), and codebase; summarize in 10 bullets — verified in Phase 0 summary output
- [x] Create `PROJECT_CHECKLIST.md` containing every task from Phases 0–8 — `PROJECT_CHECKLIST.md`
- [x] Repair single `requirements.txt` + `requirements-ml.txt` and remove duplicate `backend/requirements.txt` — `requirements.txt`, `requirements-ml.txt`, removed `backend/requirements.txt`; installed all wheel packages (`torch`, `transformers`, `sentence-transformers`, `PyPDF2`, `pdfminer.six`, `rank-bm25`, `pytesseract`, `pdf2image`, `pyyaml`) via `pip`; note `gensim` sdist requires MSVC 14.0+ on Python 3.14 Windows (works via wheels on Python 3.10–3.13 / Colab)
- [x] Add NLTK data download step (`stopwords`, `punkt`, `wordnet`) to setup script — `scripts/setup_nltk.py` executed cleanly (`stopwords`, `punkt`, `punkt_tab`, `wordnet` downloaded)
- [x] Make tests offline-safe: mock/stub encoder in tests and set `HF_HUB_OFFLINE=1` in test config — `backend/tests/conftest.py`, `pytest.ini`
- [x] Run `pytest backend/tests` and record baseline pass/fail count and runtime — `python -m pytest backend/tests -v`: 27 passed / 0 failed in 4.80s (with ML deps installed)

---

## PHASE 1 — Fix Critical & High Bugs from the Audit
- [x] Embedding fallback visibility: log WARNING when sentence-transformers/transformers fails, return `embedding_source="hash_fallback"`, show UI badge ("Semantic model offline — lexical fallback"), production config uses real model — `backend/app/services/nlp/matcher.py`, `backend/app/api/routes/health.py`, `frontend/src/components/Navbar.tsx`, `frontend/src/pages/DashboardPage.tsx`, verified by `test_embedding_engine_properties` & `test_api_health_endpoints`
- [x] Cosine scaling: replace `(dot+1)/2` in `backend/app/services/nlp/matcher.py` with `max(0, cos)` clipped to [0, 1] and update affected tests — `backend/app/services/nlp/matcher.py:130-137`, verified by `test_embedding_engine_properties` (orthogonal/opposite/zero vectors return `0.0`)
- [x] Weight-key mismatch: unify JD `scoring_weights` and `hybrid_scorer.DEFAULT_WEIGHTS` into one schema and add unit test proving weights sum to 1 over used components — `backend/app/models/job_profile.py`, `backend/app/services/nlp/matcher.py`, `backend/app/services/ranking/hybrid_scorer.py`, verified by `test_hybrid_scorer_ignores_unused_keys_and_sums_to_one`
- [x] Text-only candidates: drop sentiment/prosody/claim components when no video uploaded and renormalize remaining weights (no default 0.5 values); add unit test — `backend/app/services/ranking/hybrid_scorer.py`, `backend/app/api/routes/candidates.py`, `backend/app/api/routes/analytics.py`, `frontend/src/components/LeaderboardTable.tsx`, `frontend/src/components/CandidateDrawer.tsx`, verified by `test_hybrid_scorer_text_only_renormalizes_and_drops_multimodal` & `test_api_candidate_evaluate_and_rerank`
- [x] Upload safety: enforce file size limits (10 MB resume, 100 MB video), validate extension/MIME type, return clean 400/413 errors — `backend/app/core/config.py`, `backend/app/api/routes/candidates.py:_read_validated_upload`, verified by `test_api_upload_validation_and_size_limits`
- [x] Basic protection: add configurable API key/admin token for DELETE/write routes via `.env`, remove placeholder Mongo credentials from `config.py` — `backend/app/core/security.py`, `backend/app/core/config.py`, `.env.example`, `backend/app/api/routes/jobs.py`, `backend/app/api/routes/candidates.py`, verified by `test_api_admin_token_protection` & `test_settings_configuration`
- [x] Docstring fix: remove "TF-IDF" misnomer from hash fallback docstring — `backend/app/services/nlp/matcher.py:45-49,88-93`
- [x] Verify all Phase 1 tests pass — `python -m pytest backend/tests -v`: 31 passed / 0 failed in 57.06s

---

## PHASE 2 — Abstract-Compliant Text Pipeline
- [x] PDF extraction: PyPDF2 primary, `pdfminer.six` fallback, PyMuPDF (`fitz`) last fallback — `backend/app/services/ingestion/resume_parser.py:_extract_pdf`, verified by `test_resume_parser_pdf_pypdf2_and_pdfminer_fallback`
- [x] NLTK preprocessing actively used in matching/pipeline: URL/special-char removal, stopwords, lemmatization, preserving protected tech terms — `backend/app/services/nlp/preprocessor.py`, `backend/app/services/nlp/matcher.py`, verified by `test_nlp_preprocessor_strips_urls_and_lemmatizes` & `test_nlp_preprocessor_protected_tech_terms`
- [x] OCR for scanned PDFs: if extracted text < 50 chars, run `pdf2image` + `pytesseract`; document Windows Tesseract setup; add test with scanned sample (skip if Tesseract missing) — `backend/app/services/ingestion/resume_parser.py:_extract_pdf_via_ocr`, `docs/OCR_WINDOWS_SETUP.md`, verified by `test_resume_parser_ocr_trigger_when_text_short` (PASSED) & `test_resume_parser_scanned_pdf_ocr` (SKIPPED cleanly when Tesseract/Poppler missing)
- [x] `bert-base-uncased` encoder module (`backend/app/services/nlp/bert_encoder.py`): BERT tokenizer + mean pooling + L2 normalization (768-d), selectable via `EMBEDDING_BACKEND=bert|minilm|finetuned` — `backend/app/services/nlp/bert_encoder.py`, `backend/app/services/nlp/matcher.py`, `backend/app/core/config.py`, verified by `test_bert_encoder_shape_and_l2_normalization` & `test_embedding_backend_selector_options`
- [x] Pure-BERT ranking mode: endpoint/flag ranking candidates by `cosine(resume, JD)` alone in [0, 1] alongside hybrid enhanced mode — `matcher.py:evaluate_pure_semantic`, `candidates.py` (`ranking_mode="base"|"hybrid"`), `analytics.py` (`GET /leaderboard/{job_id}?mode=base|hybrid`), verified by `test_pure_semantic_ranking_mode_returns_zero_to_one` & `test_api_candidate_evaluate_and_rerank`
- [x] Document FastAPI vs Flask/Django choice in docs and abstract revision note (confirm preference with user) — `docs/ABSTRACT_REVISION.md`

---

## PHASE 3 — Dataset (500 resumes × 50 JDs, labelled)
- [x] Write `data/generate_dataset.py` for synthetic anonymized dataset: 50 JDs across ~8 tech roles, 500 resumes at relevance levels 2/1/0 (with paraphrased skills & keyword-stuffed negatives), TXT + sample PDF/DOCX, `data/labels.csv` (`jd_id, resume_id, relevance`) — `data/generate_dataset.py`, `data/dataset/jds.json` (50 JDs / 8 roles), `data/dataset/resumes/` (500 TXT), `data/dataset/samples/` (3 PDF + 3 DOCX), `data/labels.csv` (`2`: 150, `1`: 150, `0`: 200)
- [x] Fixed random seed for full reproducibility (template-based by default; LLM only with user approval & key) — `python data/generate_dataset.py --seed 42`
- [x] Split by JD with `GroupKFold (5 folds)` and save split file — `data/splits/group_kfold_5.json`
- [x] Add leakage check script verifying no identical resume text across folds and no JD shared across train/test — `data/check_leakage.py` (`[PASS] Zero duplicate resume texts across 500 files (500 unique SHA-256 digests)` & `[PASS] Zero JD overlap between train and test across all 5 GroupKFold splits`)
- [x] Add `data/README.md` describing generation, label semantics, and synthetic limitations — `data/README.md`

---

## PHASE 4 — Baselines (Abstract requirement)
- [x] Create `experiments/metrics.py` with MAP, nDCG@10, P@1, P@3, P@5, Precision, Recall, F1, Accuracy (threshold tuned on train folds only), latency, and peak memory — `experiments/metrics.py`
- [x] Evaluate BM25 (`rank-bm25`) baseline on 5 folds — `experiments/run_baselines.py` -> MAP `0.9245 ± 0.0186`, F1 `0.8224 ± 0.0358`, Acc `0.768` (`results/baselines.json`)
- [x] Evaluate TF-IDF + cosine (`scikit-learn`) baseline on 5 folds — `experiments/run_baselines.py` -> MAP `0.8968 ± 0.0185`, F1 `0.8452 ± 0.0106`, Acc `0.780` (`results/baselines.json`)
- [x] Evaluate Word2Vec averaged embeddings + cosine (`gensim` / PyTorch Skip-Gram on train folds) baseline on 5 folds — `experiments/run_baselines.py` (`pytorch_skipgram` fallback on Python 3.14) -> MAP `0.9902 ± 0.0082`, F1 `0.8762 ± 0.0160`, Acc `0.830` (`results/baselines.json`)
- [x] Evaluate Zero-shot `bert-base-uncased` mean-pooled + cosine on 5 folds — `experiments/run_baselines.py` -> MAP `0.9606 ± 0.0104`, F1 `0.8546 ± 0.0436`, Acc `0.818`, `0.6021s/res` (`results/baselines.json`)
- [x] Evaluate Zero-shot MiniLM (`sentence-transformers`) on 5 folds — `experiments/run_baselines.py` -> MAP `0.9808 ± 0.0076`, F1 `0.8743 ± 0.0213`, Acc `0.856`, `0.1238s/res` (`results/baselines.json`)
- [x] Save `results/baselines.json` and `results/baselines.csv` (mean ± std over folds) — `results/baselines.json`, `results/baselines.csv`

---

## PHASE 5 — Reproduce the IEEE Base Paper (simplified)
- [x] Implement structured multi-field resume (summary, skills, experience, education) and JD fields (title+description, required skills, responsibilities) in `backend/app/services/nlp/multiview/` — `backend/app/services/nlp/multiview/model.py` (`extract_resume_fields`, `extract_jd_fields`), verified by `test_multiview_augmenter_and_loss_backward_step`
- [x] Implement shared `bert-base-uncased` (or `distilbert` under `--quick`) dual encoder per field — `backend/app/services/nlp/multiview/model.py:MultiviewDualEncoder`
- [x] Implement lightweight 1–2 layer Transformer hierarchical aggregator over field vectors + pooling — `HierarchicalFieldAggregator` (`num_layers=1, nhead=8, d_model=768`), verified by `test_multiview_augmenter_and_loss_backward_step`
- [x] Implement learnable role-aware field-type embeddings — `HierarchicalFieldAggregator.field_type_emb`
- [x] Implement contrastive InfoNCE loss with in-batch negatives — `multiview_contrastive_loss` (`temperature=0.1`)
- [x] Implement hard-negative mining (BM25 / zero-shot top-ranked irrelevant resumes per JD) — `experiments/train_multiview.py:_mine_hard_negatives`
- [x] Implement offline paraphrase augmentation (synonym/skill-alias substitution, sentence shuffling, optional back-translation; optional LLM flag disabled by default) — `backend/app/services/nlp/multiview/augmenter.py`, verified by `test_multiview_augmenter_and_loss_backward_step`
- [x] Implement multiview alignment loss (`InfoNCE + λ * alignment`) — `multiview_contrastive_loss` (`lambda_align=0.5`)
- [x] Create `experiments/configs/multiview.yaml` and `experiments/train_multiview.py` (`--quick` and `--full`) plus `experiments/train_colab.ipynb` — verified by `--quick` run (`MAP=0.9486, nDCG@10=0.9924, P@1=1.0000, F1=0.9167, Acc=0.9000` in 180s)
- [x] Save checkpoint to git-ignored `models/multiview/` and document download/regeneration — `models/multiview/multiview_best.pt` (20.31 MB / 21,298,505 bytes) saved from `--full` best fold; `models/README.md` and `.gitignore` updated
- [x] Evaluate with 5-fold GroupKFold protocol and save `results/multiview.json` — `python experiments/train_multiview.py --full`: `MAP=0.9834±0.0231, nDCG@10=0.9332±0.0262, P@1=1.0000, F1=0.8294±0.0509, Acc=0.8260±0.0436` saved in `results/multiview.json`
- [x] Run ablation study (full; − alignment; − hard negatives; − hierarchical aggregation) and save `results/ablation.json` — all 4 variants evaluated on 5-fold GroupKFold and saved in `results/ablation.json` (`full_model` MAP 0.9834 / F1 0.8294; `minus_alignment_loss` MAP 0.9819 / F1 0.8163; `minus_hard_negatives` MAP 0.9892 / F1 0.8185; `minus_hierarchical_agg` MAP 0.9880 / F1 0.8451)
- [x] Integrate fine-tuned model into backend as `EMBEDDING_BACKEND=finetuned` with visible fallback warning to zero-shot BERT — `backend/app/services/nlp/matcher.py`, `backend/app/core/config.py`, verified by `test_finetuned_missing_checkpoint_logs_warning`

---

## PHASE 6 — Integrate Enhancements Cleanly
- [x] Expose two clear ranking modes in API & UI: "Base (Reproduced Paper Model)" and "Enhanced (Hybrid)" — `backend/app/api/routes/{candidates,analytics}.py` (`ranking_mode` / `?mode=base|hybrid`), `frontend/src/pages/DashboardPage.tsx`, `UploadPanel.tsx`
- [x] Ensure skill-gap, fairness redaction, claim verification (opt-in with ethics note), prosody/sentiment (opt-in), and CSV/JSON export work end to end with new model — `enable_multimodal`, `enable_prosody_sentiment`, `enable_claim_verification` opt-in in `candidates.py` & `UploadPanel.tsx` with ethics notice, multiview holistic scoring in `matcher.py`, mode-aware exports in `analytics.py` & `exporter.py`, verified by `test_api_opt_in_multimodal_and_results_endpoint`
- [x] Run honest enhancement evaluations (fairness redaction MAP invariance; claim verifier on 20–30 labeled synthetic transcripts) and save `results/enhancements.json` — `experiments/eval_enhancements.py --full`: Fairness redaction MAP before `0.9643` vs after `0.9690` (`|Δ MAP|=0.004698`, 500 resumes); Claim Verifier `P=1.0000, R=0.9333, F1=0.9655, Acc=0.9600` across 25 labeled synthetic transcripts
- [x] Write `experiments/benchmark_latency.py` measuring sec/resume per backend on CPU/GPU and save `results/latency.json` — `experiments/benchmark_latency.py --full` (20 resumes, CPU): `bm25=0.0108s`, `tfidf=0.0167s`, `minilm=0.1013s`, `bert=0.6801s`, `finetuned=0.7842s` saved to `results/latency.json`
- [x] Update frontend to show active embedding backend, 0–1 similarity score, rank, and a Results page dynamically loading `results/*.json` (no hard-coded numbers) — `GET /api/analytics/results` + `frontend/src/components/{ResultsPanel,LeaderboardTable,CandidateDrawer,UploadPanel}.tsx` + `DashboardPage.tsx` (TypeScript build & live browser demo verified in Phase 7)

---

## PHASE 7 — Testing & Verification
- [x] Unit tests for parser (PyPDF2/pdfminer/OCR-skip), preprocessing, BERT encoder shape/norm, cosine range, weight schema, metrics vs hand-computed MAP/nDCG, and training loss step — `backend/tests/{test_experiments_metrics,test_ingestion_and_nlp,test_matcher,test_config_and_db}.py`
- [x] API tests for upload → evaluate → leaderboard in both modes + error cases (bad file, oversize, missing JD) — `backend/tests/test_api.py` (`test_api_opt_in_multimodal_and_results_endpoint`, `test_api_upload_validation_and_size_limits`, `test_api_candidate_evaluate_and_rerank`)
- [x] `pytest` passes fully offline in under 2 minutes — `python -m pytest backend/tests -v`: `44 passed, 1 skipped, 1 warning in 44.72s` (`test_resume_parser_scanned_pdf_ocr` skipped without Tesseract/Poppler)
- [x] `npm run build` in `frontend/` succeeds with zero TypeScript errors — added `frontend/tsconfig.json` & `src/vite-env.d.ts`, `tsc --noEmit && vite build` passed (`✓ 2147 modules transformed` in `1m 47s`, `exit code 0`)
- [x] Manual end-to-end walkthrough (5 resumes including 1 scanned) documented with screenshots in `docs/demo_walkthrough.md` — live Chrome CDP E2E run on `127.0.0.1:5173` (`EMBEDDING_BACKEND=finetuned`), 0 console errors, 7 screenshots in `docs/screenshots/`
- [x] Re-run `experiments/` end to end with `--quick` from clean state and verify results regenerate — cleared `results/*.{json,csv}`, ran `run_baselines.py --quick`, `train_multiview.py --quick`, `eval_enhancements.py --quick`, `benchmark_latency.py --quick` (`exit code 0`), then restored full 5-fold artifacts

---

## PHASE 8 — Documentation & Submission Package
- [x] Update `README.md` with Windows setup, training/eval/run commands, architecture diagram, and results table from `results/` — updated `README.md` with Mermaid architecture diagram, Windows venv/NLTK/Vite commands, and live `results/*.json` tables + separate non-comparable IEEE column
- [x] Create `docs/RESULTS.md` with separate non-comparable column for published IEEE paper values — created `docs/RESULTS.md` covering Baselines, Multiview, 4-variant Ablations, Fairness Invariance, Claim Verifier, Latency, and explicit non-comparability caveats
- [x] Create `docs/BASE_PAPER_REPRODUCTION.md` marking each paper component reproduced/simplified/omitted with justifications — created `docs/BASE_PAPER_REPRODUCTION.md` mapping all 12 Čeović et al. components to code locations
- [x] Create `docs/ENHANCEMENTS.md` detailing each enhancement, code location, and measured evidence — created `docs/ENHANCEMENTS.md` documenting all 9 enhancements and 3 honest limitations
- [x] Create `docs/ABSTRACT_REVISION.md` with measured F1/latency/dataset figures and FastAPI/MiniLM/BERT note — finalized `docs/ABSTRACT_REVISION.md` with updated submission abstract, original vs measured table, and FastAPI/embedding rationale
- [x] Create/update `audit-reports/PROJECT_AUDIT_REPORT.md` with "Resolution" column and file evidence — created `audit-reports/PROJECT_AUDIT_REPORT.md` (`AUD-01`..`AUD-10` with Resolution + file/test evidence)
- [x] Create `docs/VIVA_NOTES.md` with 20 Q&As grounded in actual code and results — created `docs/VIVA_NOTES.md` (Q1–Q20)
- [x] Final verification: every box in `PROJECT_CHECKLIST.md` ticked with evidence — verified `0` unchecked `- [ ]` boxes remain across Phases 0–8, `python data/check_leakage.py` passed, `pytest` passed (`44 passed, 1 skipped` in latest run), and `frontend npm run build` passed (`0` TS errors)
