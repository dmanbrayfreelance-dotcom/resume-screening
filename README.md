# Automated Resume-Screening and Candidate Ranking System Using BERT-based Contextual Embeddings

*(Web Studio: **Multimodal Resume Intelligence & Screening Studio**)*

An end-to-end final-year B.Tech major project combining a **reproducible simplified IEEE base-paper implementation** (*Čeović et al., IEEE Access, Vol. 14, pp. 106601–106614, 2026*) with full-stack recruitment intelligence enhancements: dual ranking modes (**Base Paper Cosine** vs **Enhanced Hybrid**), skill-gap analysis, PII/demographic-proxy fairness redaction, adjustable rubric weights, CSV/JSON export, and strictly opt-in video speech prosody, BERT sentiment, and cross-modal claim verification.

---

## System Architecture

```mermaid
flowchart LR
    UI["React 18 + Tailwind + Recharts Studio"] -->|"/api proxy / REST"| API["FastAPI Backend"]
    subgraph Ingestion ["Document & Opt-In Media Ingestion"]
        PDF["PyPDF2 -> pdfminer.six -> PyMuPDF -> Tesseract OCR"]
        NLTK["NLTK Tokenizer & Lemmatizer (protected tech terms)"]
        OPT["Opt-In Video (Whisper ASR + Prosody + Sentiment + Claim Verifier)"]
    end
    API --> Ingestion
    subgraph Rankers ["Dual Ranking Engines"]
        BASE["Base Mode: 0-1 Cosine Similarity (bert | minilm | finetuned Multiview)"]
        HYB["Enhanced Hybrid Mode: Active-Weight Normalizer + Skill-Gap + Fairness Proxy Scrub"]
    end
    Ingestion --> Rankers
    API -->|"Motor TLS / Timeout"| DB[("MongoDB Atlas or LocalJSON Fallback")]
    EXP["experiments/*.py (5-Fold GroupKFold)"] -->|"results/*.json"| UI
```

---

## Repository Structure

```text
resume-screening/
├── Automated_Resume_Screening_ABSTRACT.pdf
├── Automated_Resume_Screening_IEEE.pdf
├── PROJECT_CHECKLIST.md
├── pytest.ini
├── requirements.txt
├── requirements-ml.txt
├── .env.example
├── audit-reports/
│   ├── PROJECT_AUDIT_REPORT.md        # Master consolidated audit + Resolution matrix
│   └── 01..09_*.md                    # Detailed baseline audit modules
├── backend/app/
│   ├── main.py                        # FastAPI entry point
│   ├── core/                          # config.py (.env), database.py (Atlas/JSON fallback), security.py
│   ├── models/                        # candidate.py, job_profile.py (unified ScoringWeights)
│   ├── api/routes/                    # health.py, jobs.py, candidates.py, analytics.py (/results, /export)
│   └── services/
│       ├── ingestion/                 # resume_parser.py (PyPDF2/pdfminer/OCR), video_transcriber.py
│       ├── nlp/                       # preprocessor.py, skill_extractor.py, bert_encoder.py, matcher.py
│       │   └── multiview/             # augmenter.py, model.py (MultiviewDualEncoder, Aggregator, InfoNCE)
│       ├── multimodal/                # sentiment_analyzer.py, prosody_vision.py, claim_verifier.py
│       ├── ranking/                   # hybrid_scorer.py, fairness_audit.py
│       └── reporting/                 # exporter.py (mode-aware CSV / JSON export)
├── backend/tests/                     # 7 offline test suites (45 passed, 1 OCR-binary skipped)
├── data/
│   ├── generate_dataset.py            # Reproducible seed-42 500-resume x 50-JD generator
│   ├── check_leakage.py               # Verifies 0 JD overlap & 500 unique resume hashes
│   ├── labels.csv                     # 500 relevance-labeled (jd_id, resume_id, relevance, fold) rows
│   ├── dataset/                       # jds.json, resumes/*.txt, samples/*.{pdf,docx}
│   ├── splits/group_kfold_5.json      # 5-fold GroupKFold split by jd_id
│   └── README.md                      # Synthetic dataset methodology & limitations
├── docs/
│   ├── ABSTRACT_REVISION.md           # Revised submission abstract with measured numbers & FastAPI rationale
│   ├── BASE_PAPER_REPRODUCTION.md     # Component matrix (Reproduced / Simplified / Omitted)
│   ├── ENHANCEMENTS.md                # Full inventory of enhancements beyond IEEE base paper
│   ├── RESULTS.md                     # Baselines, Multiview, Ablations, Fairness, Claim Verifier & Latency
│   ├── VIVA_NOTES.md                  # 20 viva defense Q&As grounded in code & measured outputs
│   ├── demo_walkthrough.md            # Live E2E walkthrough across 5 resumes (with 7 screenshots)
│   └── OCR_WINDOWS_SETUP.md           # Windows Tesseract & Poppler setup for scanned PDFs
├── experiments/
│   ├── configs/multiview.yaml         # Hyperparameters & --quick / --full config
│   ├── metrics.py                     # MAP, nDCG@10, P@k, train-only threshold F1/Acc
│   ├── run_baselines.py               # BM25, TF-IDF, Word2Vec Skip-Gram, BERT, MiniLM
│   ├── train_multiview.py             # Cached CPU or --finetune-backbone GPU + 4 ablations
│   ├── eval_enhancements.py           # Fairness redaction invariance + 25 synthetic claim transcripts
│   ├── benchmark_latency.py           # End-to-end sec/resume benchmark on CPU/GPU
│   └── train_colab.ipynb              # Ready-to-run Google Colab T4 notebook
├── frontend/                          # React 18 + Vite + Tailwind CSS + Recharts studio
├── models/                            # Git-ignored checkpoints + models/README.md regeneration guide
├── results/                           # baselines.{json,csv}, multiview.json, ablation.json, enhancements.json, latency.json
└── scripts/setup_nltk.py              # Offline-friendly NLTK resource downloader
```

---

## Windows Setup Guide

### 1. Backend Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -r requirements-ml.txt

# Download required NLTK resources (stopwords, punkt, punkt_tab, wordnet)
python scripts/setup_nltk.py
```
Optional scanned-PDF OCR support on Windows requires Tesseract & Poppler binaries — see [docs/OCR_WINDOWS_SETUP.md](docs/OCR_WINDOWS_SETUP.md). If omitted, digital PDF/DOCX/TXT extraction works normally and scanned image PDFs log a clean fallback warning.

### 2. Configuration (`.env`)
Copy `.env.example` to `.env` if you want custom credentials or backend overrides:
```powershell
Copy-Item .env.example .env
```
Key settings in `.env`:
- `EMBEDDING_BACKEND`: `bert` (`bert-base-uncased` 768-d, default), `minilm` (SentenceTransformer 384-d), `fastembed` (Torch-free ONNX MiniLM 384-d), or `finetuned` (uses `models/multiview/multiview_best.pt`, logging a warning and falling back to `bert` if absent).
- `ALLOW_EMBEDDING_FALLBACK`: `false` (default — refuses silent hash-based fallback when a Transformer backend cannot load; set `true` only for lean environments without `torch`/`transformers` such as Render 512 MB).
- `FASTEMBED_CACHE_DIR` / `FASTEMBED_THREADS`: model cache location and CPU concurrency for the ONNX MiniLM path (defaults: `./models_cache/fastembed`, `1`).
- `MONGODB_URI`: Optional MongoDB Atlas URI (leave unset for zero-dependency offline JSON storage under `data/fallback_store/`).
- `ADMIN_API_KEY`: Optional token guarding write & `DELETE` endpoints via `X-API-Key` or `Authorization: Bearer`.

### 3. Frontend Setup
```powershell
Set-Location frontend
npm install
npm run build      # Runs the Vite production build
```

### 4. Render Backend Deployment

The repository pins Python `3.11.11` in `.python-version`, which keeps the deployed API compatible with Render. Configure the web service with:

```text
Build Command: pip install -r backend/requirements.txt
Start Command: python -m uvicorn backend.app.main:app --host 0.0.0.0 --port $PORT
```

If Render defines `CORS_ORIGINS` as an environment variable, include `https://resume-screening-frontend-nine.vercel.app` in its JSON array.

The Render dependency profile intentionally excludes `requirements-ml.txt`. To activate real semantic embeddings without installing Torch, set `EMBEDDING_BACKEND=fastembed`, `ALLOW_EMBEDDING_FALLBACK=true`, and `FASTEMBED_THREADS=1`. FastEmbed downloads the ONNX MiniLM model into `FASTEMBED_CACHE_DIR` on its first startup; if that download or inference fails, the API remains available using the deterministic hash fallback. Install `requirements-ml.txt` locally to run BERT, transformer sentiment, Whisper, or experiments.

---

## Training, Evaluation & Benchmarking Commands

Generate or verify the dataset (already pre-generated in `data/`):
```powershell
python data/generate_dataset.py
python data/check_leakage.py
```

Run baselines, multiview training, enhancement checks, and latency benchmarks:
```powershell
# Use --quick for a fast subset smoke check, or --full for the complete 5-fold benchmark
$env:HF_HUB_OFFLINE="1"
python experiments/run_baselines.py --full
python experiments/train_multiview.py --full
python experiments/eval_enhancements.py --full
python experiments/benchmark_latency.py --full
```
On Google Colab T4 GPU, open [experiments/train_colab.ipynb](experiments/train_colab.ipynb) to run `train_multiview.py --full --finetune-backbone`.

---

## Running the Web Application & Tests

Start backend and frontend (two terminals from repository root):
```powershell
# Terminal 1 — FastAPI backend (port 8000, uses default EMBEDDING_BACKEND=bert)
$env:HF_HUB_OFFLINE="1"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000

# Terminal 2 — React / Vite dev studio (port 5173, proxies /api -> 8000)
Set-Location frontend; npm run dev -- --host 127.0.0.1 --port 5173
```
- Web Studio: `http://127.0.0.1:5173/` (see **Experiment Results** tab for live charts from `results/*.json`)
- OpenAPI Swagger Docs: `http://127.0.0.1:8000/docs`

Run the offline automated test suite (`45 passed, 1 skipped` in ~32s):
```powershell
python -m pytest backend/tests -v
```

---

## Measured Results Summary (`results/*.json`)

Evaluated under **5-fold GroupKFold by `jd_id`** on our **500-resume × 50-JD** synthetic anonymized benchmark. The rightmost column lists the reference IEEE base paper figures **separately and strictly non-comparably** (different corpus, training budget, and curation).

| Model | MAP (mean ± std) | nDCG@10 | P@1 | F1 (thr tuned) | Accuracy | CPU Latency (`s/res`) | IEEE Paper (published, different dataset — not directly comparable) |
|---|---:|---:|---:|---:|---:|---:|---|
| `bm25` | `0.9214 ± 0.0153` | `0.9882` | `1.0000` | `0.8231 ± 0.0358` | `0.7700` | `0.0100` | `0.365` MAP (Authors' IT); `0.787` (RJDB) |
| `tfidf_cosine` | `0.8972 ± 0.0195` | `0.9845` | `1.0000` | `0.8440 ± 0.0094` | `0.7780` | `0.0165` | Not reported |
| `word2vec_cosine` | `0.9906 ± 0.0087` | `0.9951` | `1.0000` | `0.8641 ± 0.0308` | `0.8100` | `0.1693` (fold eval) | Not reported |
| `bert_base_uncased` | `0.9606 ± 0.0104` | `0.9776` | `0.9800` | `0.8546 ± 0.0436` | `0.8180` | `0.7964` (`0.6267` fold eval) | Not reported standalone |
| `minilm_l6_v2` | `0.9808 ± 0.0076` | `0.9879` | `1.0000` | **`0.8743 ± 0.0213`** | **`0.8560`** | **`0.2161`** (`0.0861` fold eval) | Distilled CPU deployment choice |
| `multiview_full` *(UNVERIFIED — checkpoint missing)* | `0.9834 ± 0.0231` | `0.9332` | `1.0000` | `0.8294 ± 0.0509` | `0.8260` | `N/A` (checkpoint absent) | **`0.852 ± 0.058` MAP / `0.922 ± 0.062` nDCG@10** (IT); `0.892` MAP (RJDB) |

### Key Documentation & Submission Package Links
- **Complete Benchmark & Ablation Tables:** [docs/RESULTS.md](docs/RESULTS.md)
- **IEEE Base Paper Reproduction Mapping:** [docs/BASE_PAPER_REPRODUCTION.md](docs/BASE_PAPER_REPRODUCTION.md)
- **Enhancements & Verification Metrics:** [docs/ENHANCEMENTS.md](docs/ENHANCEMENTS.md)
- **Revised Project Abstract:** [docs/ABSTRACT_REVISION.md](docs/ABSTRACT_REVISION.md)
- **Live E2E Walkthrough & Screenshots:** [docs/demo_walkthrough.md](docs/demo_walkthrough.md)
- **Viva Preparation (20 Q&As):** [docs/VIVA_NOTES.md](docs/VIVA_NOTES.md)
- **Master Audit & Resolution Matrix:** [audit-reports/PROJECT_AUDIT_REPORT.md](audit-reports/PROJECT_AUDIT_REPORT.md)
- **Complete Execution Checklist:** [PROJECT_CHECKLIST.md](PROJECT_CHECKLIST.md)
