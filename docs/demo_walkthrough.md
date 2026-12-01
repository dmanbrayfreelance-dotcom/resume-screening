# End-to-End Live Demo Walkthrough

This document records the complete manual/browser end-to-end verification run performed against the live FastAPI backend (`EMBEDDING_BACKEND=finetuned`, `multiview_finetuned` checkpoint) and React/Vite frontend (`http://127.0.0.1:5173/`) via headless Google Chrome (`chrome.exe` CDP automation, **0 console errors**).

---

## 1. Environment Startup Commands

Start Backend (Terminal 1, from repo root):
```powershell
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
$env:EMBEDDING_BACKEND="finetuned"
python -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```

Start Frontend (Terminal 2, from `frontend/`):
```powershell
npm run dev -- --host 127.0.0.1 --port 5173
```

---

## 2. Walkthrough Steps & Verified Screenshots

### Step 1 — Initial Dashboard Health & Active Model Status
- Opened `http://127.0.0.1:5173/`.
- Verified top cards displayed **Storage: Local JSON (Offline fallback mode)**, **Embedding Engine: `multiview_finetuned` (`backend=finetuned · Whisper base`)**, and **Governance: Advisory Mode**.

![Dashboard Initial State](screenshots/01_dashboard_home.png)

---

### Step 2 — Create Target Job Profile via Modal UI
- Clicked **`+ Create Job Profile`** and submitted:
  - **Title:** `Senior AI / ML Systems Engineer Demo`
  - **Department / Location:** `AI Research` / `Remote`
  - **Required Skills:** `Python, PyTorch, Transformers, FastAPI, Docker`
  - **Preferred Skills:** `Kubernetes, Whisper`
- Backend returned `POST /api/jobs/ -> 201 Created` (`job_id = 9b4935e2-1dbc-435a-b9d1-0b4e02daa11b`), automatically activating the new profile in the selector.

![Create Job Modal](screenshots/02_create_job_modal.png)

---

### Step 3 — Verify Ranking Mode Selector & Opt-In Multimodal Consent UI
- Switched to the **Ingest Candidate** tab.
- Confirmed **Evaluation Ranking Mode** buttons (`Enhanced (Hybrid)` and `Base (Paper Cosine)`) are rendered clearly.
- Confirmed **`Opt-In: Enable Multimodal Video Analysis`** checkbox is **unchecked by default** (`checked = false`) alongside the **Ethics Notice**, and the video dropzone remains gated until explicitly opted in.

![Ingest Opt-In UI](screenshots/03_ingest_opt_in.png)

---

### Step 4 — Upload 5 Sample Resumes (PDF, DOCX, TXT × 2, Scanned PDF)

Kept **`Enhanced (Hybrid)`** selected and ingested 5 heterogeneous candidate files sequentially:

| # | Format | Input File | Candidate Label | Overall Fit | Recommendation | `0–1` Cosine | Skills Coverage | Backend Source |
|---|---|---|---|---:|---|---:|---:|---|
| 1 | PDF | `data/dataset/samples/res_0001.pdf` | `Aarav PDF (Strong AI)` | `76.9%` | Hire | `0.7274` | `100%` (7 matched) | `multiview_finetuned` |
| 2 | DOCX | `data/dataset/samples/res_0002.docx` | `Priya DOCX (Strong AI)` | `77.5%` | Hire | `0.7278` | `100%` (7 matched) | `multiview_finetuned` |
| 3 | TXT | `data/dataset/resumes/res_0004.txt` | `Daniel TXT (Partial)` | `38.4%` | Consider Alternate Role | `0.6234` | `40%` (3 matched) | `multiview_finetuned` |
| 4 | TXT | `data/dataset/resumes/res_0007.txt` | `Sofia TXT (Off-Domain)` | `58.1%` | Hold / Revisit | `0.0000` | `100%` (7 matched) | `multiview_finetuned` |
| 5 | Scanned PDF | `data/dataset/samples/scanned_demo.pdf` | `Scanned OCR Demo PDF` | `0%` | Consider Alternate Role | `0.0000` | `0%` (0 matched) | `multiview_finetuned` |

**Scanned PDF Behavior Observed (Honest Hardware Limitation):**
- Uploading the rasterized image-only PDF (`scanned_demo.pdf`) extracted `<50` characters via PyPDF2/pdfminer/PyMuPDF and triggered OCR fallback cleanly without throwing an HTTP error (`POST /api/candidates/evaluate -> 201 Created`).
- Because Tesseract and Poppler binaries are not installed on this Windows host, the backend logged:
  `WARNING - Scanned PDF detected (<50 chars), but OCR via pdf2image/pytesseract failed (Unable to get page count. Is poppler installed and in PATH?). See docs/OCR_WINDOWS_SETUP.md for Tesseract & Poppler setup.`
  and scored the empty extracted text transparently as `0%` (`0.0000` cosine) at Rank #5.

---

### Step 5 — Compare `Enhanced (Hybrid)` vs `Base (Paper)` Leaderboard Rankings

#### Mode A: `Enhanced (Hybrid)` Leaderboard
Ranked by weighted rubric fit (`skill_match + experience_match + education_match + semantic_fit`), returning:
1. `Priya DOCX (Strong AI)` — `77.5%` (`cos 0.7278`, `100%` skills)
2. `Aarav PDF (Strong AI)` — `76.9%` (`cos 0.7274`, `100%` skills)
3. `Sofia TXT (Off-Domain)` — `58.1%` (`cos 0.0000`, `100%` skill keywords)
4. `Daniel TXT (Partial)` — `38.4%` (`cos 0.6234`, `40%` skills)
5. `Scanned OCR Demo PDF` — `0%` (`cos 0.0000`, `0%` skills)

![Leaderboard Hybrid Mode](screenshots/04_leaderboard_hybrid.png)

#### Mode B: `Base (Paper)` Leaderboard
Toggling **`Base (Paper)`** triggers `GET /api/analytics/leaderboard/...?mode=base` and re-ranks strictly by `multiview_finetuned` `0–1` cosine similarity:
1. `Priya DOCX (Strong AI)` — `72.8%` (`cos 0.7278`)
2. `Aarav PDF (Strong AI)` — `72.7%` (`cos 0.7274`)
3. `Daniel TXT (Partial)` — `62.3%` (`cos 0.6234`)
4. `Sofia TXT (Off-Domain)` — `0%` (`cos 0.0000`)
5. `Scanned OCR Demo PDF` — `0%` (`cos 0.0000`)

**Key Diagnostic Insight:** Notice how `res_0007.txt` (`Sofia TXT`, a synthetic keyword-stuffed negative from `data/dataset`) matched 100% of surface skill tokens under the hybrid rubric (`58.1%`, Rank #3), whereas switching to **`Base (Paper)` (`multiview_finetuned`)** penalized the keyword-stuffed prose (`0.0000` semantic similarity) and ranked the genuine partial candidate `Daniel TXT` (`0.6234`) cleanly at Rank #3 above it.

![Leaderboard Base Paper Mode](screenshots/05_leaderboard_base.png)

---

### Step 6 — Inspect Candidate Scorecard & Skill Gap Visualization
- Clicked **Priya DOCX (`cand-a12fb435`)** -> opened **CandidateDrawer** displaying `cos: 0.7278` and `multiview_finetuned` badges -> opened **Skill Gap** tab showing 100% coverage (`Docker`, `FastAPI`, `PyTorch`, `Python`, etc.), competency radar, and recommendations.

![Candidate Skill Gap Drawer](screenshots/06_candidate_skill_gap.png)

---

### Step 7 — Verify Dynamic `Experiment Results` Dashboard (`GET /api/analytics/results`)
- Opened **Experiment Results** tab (`GET /api/analytics/results -> 200 OK`).
- Verified active backend badge (`backend: finetuned (multiview_finetuned)`) and dynamic comparison tables loaded directly from `results/*.json` (`bm25 0.9245 ± 0.0186`, `tfidf_cosine 0.8968 ± 0.0185`, `word2vec_cosine 0.9902 ± 0.0082`, `bert_base_uncased 0.9606 ± 0.0104`, `minilm_l6_v2 0.9808 ± 0.0076`, `multiview_full 0.9834 ± 0.0231`).

![Experiment Results Tab](screenshots/07_experiment_results.png)
