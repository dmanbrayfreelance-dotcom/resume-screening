# B.Tech Major Project Viva Preparation — 20 Questions & Model Answers

All answers below correspond strictly to the implemented modules, Git commits, experimental JSONs (`results/*.json`), and live verification results in this repository.

---

### Q1. How does your system differ from a keyword-based ATS?
A traditional ATS relies on Boolean rules and exact keyword matching (TF-IDF / BM25), failing when a candidate writes `"neural network modeling"` instead of `"deep learning"` (`bm25` MAP `0.9245` / `tfidf` MAP `0.8968` vs contextual `minilm` `0.9808` and `multiview_full` `0.9834`) and falling for keyword-stuffed resumes. Our system uses contextual BERT/multiview embeddings plus taxonomy alias canonicalization (`skill_extractor.py`) and contrastive training (`multiview/`) to rank contextual meaning above surface repetition.

### Q2. What IEEE base paper does your project build upon, and how did you reproduce it?
Our reference paper is Čeović et al., *"Multiview Job–Resume Matching With Contrastive Learning and LLM-Based Paraphrase Augmentation"* (*IEEE Access*, Vol. 14, pp. 106601–106614, 2026). We reproduced its simplified core pipeline in `backend/app/services/nlp/multiview/` and `experiments/train_multiview.py`: structured 4-field resume and 3-field JD parsing, shared `bert-base-uncased` 768-d mean pooling, learnable role-aware field-type embeddings (`field_type_emb`), a 1-layer 8-head Transformer aggregator (`HierarchicalFieldAggregator`), InfoNCE contrastive loss ($\tau = 0.1$), BM25 hard-negative mining ($k=2$), and paraphrase MSE alignment ($\lambda = 0.5$).

### Q3. Why did you simplify parts of the IEEE paper rather than copying every detail?
The IEEE authors trained end-to-end across all BERT parameters on proprietary corporate recruitment data using paid OpenAI `o4-mini` API calls for paraphrasing and 5 curated hard negatives per job. On our laptop CPU (`Python 3.14`), encoding `2,875` unique structured fields once (`models/multiview/field_cache_bert.pt`, ~509 s) and training the hierarchical aggregator across 5 GroupKFold folds + 4 ablations fits cleanly in ~40 minutes, while `--finetune-backbone` (`experiments/train_colab.ipynb`) enables full top-layer BERT unfreezing on a free Google Colab T4 GPU. Defaulting paraphrase augmentation to offline synonym substitution and sentence shuffling (`augmenter.py`) removes paid API dependency.

### Q4. Can you claim your reproduced model "beat" the IEEE paper's published MAP of 0.852 / 0.892?
**No — and we explicitly forbid that claim in `docs/RESULTS.md`.** Although our `multiview_full` model scores `MAP = 0.9834 ± 0.0231` on our 500-resume synthetic benchmark while Čeović et al. report `0.852` (Authors' IT dataset) and `0.892` (RJDB), those figures come from completely different datasets, negative pools, and label distributions. Valid comparisons are made strictly *within* our shared 5-fold GroupKFold split (where `multiview_full` improves MAP over zero-shot `bert_base_uncased` from `0.9606` to `0.9834` and `P@1` from `0.9800` to `1.0000`).

### Q5. In your ablation study, why did `minus_hierarchical_agg` achieve slightly higher F1 (`0.8451`) than `full_model` (`0.8294`)?
Because on a 500-resume dataset (only 40 JDs per training fold) with *frozen* CPU BERT field vectors, an 8-head `768-d` Transformer (`HierarchicalFieldAggregator`) has higher parameter capacity than simple parameter-free field mean pooling (`minus_hierarchical_agg`), causing mild overfitting near the binary classification threshold (`Recall 0.7200` vs `0.7400`). Meanwhile, removing paraphrase alignment (`minus_alignment_loss`) consistently drops MAP (`0.9834 -> 0.9819`), P@1 (`1.0000 -> 0.9800`), and F1 (`0.8294 -> 0.8163`), demonstrating the value of multiview regularization.

### Q6. Why did Word2Vec Skip-Gram (`MAP = 0.9902`) score so high in `baselines.json`?
Two transparent reasons: (1) Because `gensim` lacks prebuilt Windows wheels for Python 3.14 without MSVC 14.0+, `run_baselines.py` trains a deterministic fold-local PyTorch Skip-Gram model strictly on that fold's training tokens (`word2vec_backend = "pytorch_skipgram"`), and (2) our synthetic dataset uses consistent domain vocabulary clusters per role. Word2Vec memorizes domain co-occurrences effectively on synthetic templates, whereas contextual Transformers generalize to unseen vocabulary outside training domains.

### Q7. How did you construct the 500-resume dataset and prevent data leakage?
`data/generate_dataset.py` (fixed seed `42`) generates 50 unique JDs across 8 tech tracks and 500 unique anonymized resumes (10 per JD: `3` strong paraphrased fits labeled `2`, `3` partial fits labeled `1`, `2` keyword-stuffed negatives labeled `0`, and `2` out-of-domain negatives labeled `0`). `data/check_leakage.py` verifies `500` unique SHA-256 hashes (zero duplicate resumes) and confirms via `data/splits/group_kfold_5.json` that zero `jd_id`s overlap between train and test in any fold. Binary classification thresholds are tuned strictly on training folds (`tune_threshold_on_train()`).

### Q8. What did your live E2E walkthrough reveal about `Base (Paper)` vs `Enhanced (Hybrid)` modes?
Uploading `res_0007.txt` (a keyword-stuffed negative containing required skill names in low-relevance prose) showed a real contrast: under `Enhanced (Hybrid)` (`35%` exact skill weight), matching skill keywords yielded `58.1%` fit (`Rank #3`), whereas switching to `Base (Paper)` (`multiview_finetuned`) rated the incoherent text at **`0.0000` cosine (`Rank #4`)**, ranking the genuine partial candidate `Daniel TXT` (`0.6234` cosine) higher cleanly. Keeping both modes side-by-side gives recruiters transparent diagnostic insight.

### Q9. How did you fix cosine similarity scaling in `matcher.py`?
The original code computed `(np.dot(v1, v2) + 1.0) / 2.0`, which inflated orthogonal vectors (`dot = 0.0`) to `0.50` (`50%`) similarity and returned `0.50` even for zero vectors! We replaced it with true cosine similarity `np.dot(v1, v2) / (||v1|| * ||v2||)` clipped strictly to `[0.0, 1.0]` (`max(0.0, min(1.0, cos))`), returning `0.0` explicitly for zero-norm inputs (`test_matcher.py`).

### Q10. How are missing modalities handled for text-only resumes?
Previously, when no video was uploaded, text-only candidates fell back to hardcoded placeholder scores (`0.5` / `75.0`), diluting real resume differences. Now `hybrid_scorer.py` inspects which modalities were actually evaluated, omits `multimodal_presentation`, `sentiment_engagement`, and `claim_credibility` cleanly when `has_multimodal=False`, and **renormalizes active text weights** (`skill_match`, `experience_match`, `education_match`, `semantic_fit`) to sum to `1.0` (`test_hybrid_scorer_text_only_renormalizes_and_drops_multimodal`).

### Q11. Why did you keep FastAPI instead of Flask or Django mentioned in the original abstract?
FastAPI runs on ASGI and supports native `async`/`await` for `motor` MongoDB queries and non-blocking multipart uploads (`resume_file` + `video_file`), validates inputs strictly using Pydantic v2 (`ScoringWeights` with `extra="forbid"`), provides built-in Swagger UI at `/docs`, and supports clean `Depends(require_admin_token)` auth. This choice is documented transparently in `docs/ABSTRACT_REVISION.md`.

### Q12. What happens when `sentence-transformers` or Hugging Face weights are offline or missing?
`SemanticEmbeddingEngine` (`matcher.py`) never fails silently: it logs an explicit `WARNING`, transitions to `embedding_source="hash_fallback"` (sub-word/bigram hashing — fixed from the earlier `"TF-IDF"` docstring misnomer), exposes `is_embedding_fallback: true` via `/api/health`, and renders a visible amber warning badge (`"Semantic model offline — lexical fallback"`) in the React navbar and dashboard banner. Similarly, missing `multiview_best.pt` logs a warning and falls back to zero-shot BERT (`test_finetuned_missing_checkpoint_logs_warning`).

### Q13. How does multi-format PDF parsing + OCR work?
In `resume_parser.py`, PDF extraction runs in order: (1) `PyPDF2.PdfReader` (primary, per abstract), (2) `pdfminer.six` fallback if extracted text `< 50` chars, (3) `PyMuPDF` (`fitz`) fallback, and (4) `pdf2image` + `pytesseract` OCR (`_extract_pdf_via_ocr`) if still `< 50` chars. When Tesseract/Poppler host binaries are missing (as verified on our Windows test host using `scanned_demo.pdf`), it logs a setup warning pointing to `docs/OCR_WINDOWS_SETUP.md` and returns gracefully without HTTP 500.

### Q14. How is NLTK preprocessing preserved without corrupting skills like `C++` or `.NET`?
`NLPPreprocessor` (`preprocessor.py`) strips URLs and email addresses first, temporarily substitutes protected multi-character tech tokens (`C++`, `C#`, `.NET`, `Node.js`, `Next.js`, `CI/CD`, `AI/ML`) with placeholder tokens before punctuation cleanup/tokenization (`word_tokenize`), removes NLTK English stopwords, applies `WordNetLemmatizer`, and restores canonical tech tokens afterwards (`test_nlp_preprocessor_protected_tech_terms`).

### Q15. How do you prove fairness PII/proxy redaction does not hurt ranking accuracy?
In `experiments/eval_enhancements.py --full`, we injected synthetic candidate names, emails, phone numbers, locations, DOBs, age strings, and gendered pronouns across all 500 resumes and measured zero-shot BERT ranking before vs after `ResumeParser` + `FairnessAuditor` redaction (`GENDER_PRONOUNS_REGEX`, `DATE_OF_BIRTH_REGEX`, `AGE_MENTION_REGEX`). MAP shifted from `0.9643` to `0.9690` (`|Δ MAP| = 0.004698`, slight improvement due to PII noise removal), proving invariance (`results/enhancements.json`).

### Q16. Why are video prosody, sentiment, and claim verification strictly opt-in?
Vocal pitch, speaking rate (`WPM`), filler words, and camera framing can introduce accent, disability, or hardware bias under hiring regulations (EU AI Act / EEOC guidelines). Therefore `enable_multimodal` defaults to `False` in `candidates.py` and in `UploadPanel.tsx` alongside an explicit Ethics & Privacy Notice, and even when enabled, every score carries `is_advisory_only=True` with automated rejection strictly prohibited.

### Q17. How accurate is Cross-Modal Claim Verification, and what is its main limitation?
Across 25 labeled synthetic `(resume, transcript)` pairs (`10` aligned, `15` containing tenure exaggeration or unbacked executive titles like `CTO`/`Director`/`Principal`), `claim_verifier.verify_claims` achieved **`Precision = 1.0000`**, **`Recall = 0.9333`**, **`F1 = 0.9655`**, and **`Accuracy = 0.9600`** (`TP=14, FP=0, TN=10, FN=1`), separating clean vs flagged credibility scores (`92.87%` vs `74.30%`). Its transparent limitation is relying on regexes: written number words like `"over seven years"` (`claim_24`) were not parsed into digits (`FN = 1`).

### Q18. What security protections protect the API and file uploads?
1. Placeholder MongoDB Atlas credentials were removed from `config.py` (loaded exclusively from `.env`).
2. Write and `DELETE` endpoints require `ADMIN_API_KEY` (`X-API-Key` or `Authorization: Bearer`) when set in `.env` (`security.py`, tested in `test_api_admin_token_protection`).
3. Multipart uploads stream chunk-by-chunk validating allowed extensions, MIME types, non-empty payloads, and max sizes (`10 MB` resume / `100 MB` video), returning clean `400` / `413` HTTP responses (`test_api_upload_validation_and_size_limits`).

### Q19. Why does MongoDB fallback cleanly when offline, and how does frontend dev connect cleanly?
`DatabaseManager` (`database.py`) uses `motor` with `certifi` TLS and an automatic timeout failover (`LocalJSONDatabase` storing JSON under `data/fallback_store/`). On the frontend, Vite's dev proxy (`vite.config.ts`) routes `/api` directly to `http://127.0.0.1:8000` when `import.meta.env.DEV` is true and `VITE_API_BASE_URL` is unset (`client.ts`), avoiding trailing-slash `307` redirects or remote network failures during local demos.

### Q20. How fast are tests and experiment scripts, and how do you guarantee reproducibility?
- Offline unit & integration tests (`pytest backend/tests -v` with `HF_HUB_OFFLINE=1` and stubbed encoders in `conftest.py`): **`44 passed, 1 skipped` in `44.72 s`** (the skipped test checks real Tesseract/Poppler OCR binaries when absent).
- Frontend verification (`npm run build` running `tsc --noEmit && vite build`): passes with **0 TypeScript errors**.
- Every script in `experiments/` supports both `--quick` (smoke check regenerating all `results/` files in minutes) and `--full` (deterministic 5-fold seed `42`), feeding the frontend `Experiment Results` tab dynamically via `GET /api/analytics/results`.
