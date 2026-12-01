# Revised Project Abstract & Measured Alignment Note

> **Submission Guidance:** The original approved project abstract (`Automated_Resume_Screening_ABSTRACT.pdf`) cited unverified placeholder metrics (`89.9%` F1-score and `0.45 s` per resume) and named `Flask/Django`. Below is the **revised, evidence-backed abstract** updated directly from `results/*.json`, followed by a transparent diff table and architectural justifications.

---

## 1. Revised Submission Abstract

**Title:** Automated Resume-Screening and Candidate Ranking System Using BERT-based Contextual Embeddings

In modern recruitment workflows, Human Resource (HR) teams process large volumes of heterogeneous resumes, where manual review is slow and error-prone and traditional Applicant Tracking Systems (ATS) rely on brittle keyword rules that miss semantic equivalences and remain vulnerable to keyword stuffing. This project presents an end-to-end **Automated Resume-Screening and Candidate Ranking System** powered by contextual Transformer embeddings and configurable multi-criteria decision support. The system ingests resumes in PDF, DOCX, and TXT formats via `PyPDF2` with `pdfminer.six`, `PyMuPDF`, and `pdf2image` + `pytesseract` OCR fallback for scanned documents, normalizes text with NLTK (preserving protected technical tokens such as `C++`, `.NET`, `Node.js`, and `CI/CD`), and encodes resumes and Job Descriptions (JDs) through configurable Transformer backends (`EMBEDDING_BACKEND=bert|minilm|finetuned`). Alongside zero-shot `bert-base-uncased` and low-latency `all-MiniLM-L6-v2` encoders, we implement a simplified multiview contrastive dual-encoder reproduced from Čeović et al. (*IEEE Access*, 2026) combining structured section extraction (`summary, skills, experience, education`), learnable role-aware field embeddings, a lightweight hierarchical Transformer aggregator, BM25 hard-negative mining, and offline paraphrase consistency loss. Two ranking modes are provided through a **FastAPI** asynchronous REST API and **React + Tailwind CSS** studio: **(1) Base Mode** using pure `0–1` cosine similarity, and **(2) Enhanced Hybrid Mode** synthesizing semantic similarity with skill-gap analysis, PII/demographic-proxy fairness redaction, adjustable rubric weights, and strictly opt-in video prosody, BERT sentiment, and cross-modal claim verification. Evaluated under **5-fold GroupKFold by `jd_id`** on a reproducible synthetic anonymized corpus of **500 resumes across 50 JDs** with zero JD or duplicate-resume leakage, zero-shot **`bert-base-uncased`** achieves **MAP = `0.9606 ± 0.0104`**, **F1 = `85.46% ± 4.36%`**, and **`0.6801 s/resume`** end-to-end CPU inference latency (`0.6021 s/resume` batched), outperforming lexical **`tf-idf`** (`F1 = 84.52%`, `MAP = 0.8968`) and **`bm25`** (`F1 = 82.24%`, `MAP = 0.9245`) in semantic screening, while lightweight **`all-MiniLM-L6-v2`** reaches **`MAP = 0.9808 ± 0.0076`** and **`F1 = 87.43% ± 2.13%`** at **`0.1013 s/resume`** on CPU. The reproduced multiview contrastive model achieves **`MAP = 0.9834 ± 0.0231`**, **`P@1 = 1.0000`**, and **`F1 = 82.94% ± 5.09%`** (`0.7842 s/resume` CPU), and PII/proxy redaction preserves ranking quality (`MAP = 0.9643 -> 0.9690`, `|Δ MAP| = 0.0047`).

---

## 2. Original Abstract Claims vs Measured Numbers

| Item | Original Approved Abstract | Measured in This Repository (`results/*.json`) | Source File / Explanation |
|---|---|---|---|
| **Dataset Scope** | 500 anonymized resumes, 50 JDs (missing from initial repo) | **500 unique anonymized resumes × 50 JDs** across 8 roles, 5-fold GroupKFold (`0` leakage) | [generate_dataset.py](../data/generate_dataset.py), [labels.csv](../data/labels.csv) |
| **F1-Score (Zero-Shot `bert-base-uncased`)** | Claimed `89.9%` | **`85.46% ± 4.36%`** (`Precision 81.86%`, `Recall 89.67%`, `Accuracy 81.80%`) | [baselines.json](../results/baselines.json) |
| **F1-Score (`all-MiniLM-L6-v2` Distilled)** | Not separated | **`87.43% ± 2.13%`** (`Precision 91.77%`, `Recall 84.00%`, `Accuracy 85.60%`) | [baselines.json](../results/baselines.json) |
| **F1-Score (Reproduced `multiview_full`)** | Not in original abstract | **`82.94% ± 5.09%`** (`MAP = 0.9834`, `P@1 = 1.0000`, `Accuracy 82.60%`) | [multiview.json](../results/multiview.json) |
| **CPU Latency per Resume** | Claimed `0.45 s` | **`0.6801 s`** (`bert-base-uncased`), **`0.1013 s`** (`minilm`), **`0.7842 s`** (`finetuned`) | [latency.json](../results/latency.json) |
| **Baselines Evaluated** | TF-IDF and Word2Vec mentioned | **5 Baselines:** BM25 (`F1 82.24%`), TF-IDF (`F1 84.52%`), Word2Vec Skip-Gram (`F1 87.62%`), BERT (`F1 85.46%`), MiniLM (`F1 87.43%`) | [run_baselines.py](../experiments/run_baselines.py), [baselines.json](../results/baselines.json) |
| **Future Enhancements Listed** | Bias detection, skill-gap, OCR | **Implemented:** PII/proxy fairness redaction (`|Δ MAP|=0.0047`), skill-gap recommender, PDF OCR fallback, plus opt-in Whisper/claim verifier (`F1 0.9655`) | [enhancements.json](../results/enhancements.json), [OCR_WINDOWS_SETUP.md](OCR_WINDOWS_SETUP.md) |

---

## 3. Architectural Justifications

### 3.1 FastAPI vs. Flask / Django
The original abstract referenced **Flask/Django** for the Python web layer. We retained **FastAPI** (ASGI) for four measurable engineering benefits:
1. **Native Asynchronous Concurrency:** `async`/`await` handlers integrate directly with `motor` async MongoDB Atlas queries and streamed multipart file uploads (`resume_file` + optional `video_file`) with byte-limit enforcement.
2. **Strict Schema Enforcement via Pydantic v2:** Models such as `ScoringWeights` (`extra="forbid"`), `JobProfile`, and `Candidate` enforce field invariants automatically at request boundaries rather than ad-hoc form checks.
3. **Interactive API Documentation:** Auto-generates OpenAPI/Swagger UI at `/docs`, accelerating testing and viva demonstrations.
4. **Security Dependency Injection:** Clean `Depends(require_admin_token)` protection across write and `DELETE` endpoints via `X-API-Key` or `Authorization: Bearer`.

### 3.2 Selectable Embedding Backends (`EMBEDDING_BACKEND=bert|minilm|finetuned`)
- **`bert` (`bert-base-uncased`, 768-d mean-pooled):** Directly implements the approved abstract's encoder via attention-masked token averaging and L2 normalization (`0.6801 s/resume` CPU).
- **`minilm` (`sentence-transformers/all-MiniLM-L6-v2`, 384-d):** Lightweight bi-encoder offering 6.7× faster CPU inference (`0.1013 s/resume`) with high screening F1 (`87.43%`) for interactive web hosting.
- **`finetuned` (`MultiviewEmbeddingService`):** Reproduces Čeović et al.'s structured multi-field contrastive dual-encoder with hierarchical field aggregation (`MAP = 0.9834`, `0.7842 s/resume` CPU), falling back cleanly with a logged `WARNING` to zero-shot BERT if the checkpoint file is absent.
