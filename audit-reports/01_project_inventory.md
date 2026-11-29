# Audit Report 01: Comprehensive Project Inventory & Asset Discovery

**Audit Date:** 2026-11-29  
**Auditor:** Senior Software Architect, IEEE Research Reviewer & ML Research Auditor  
**Project Workspace:** `c:\Users\Welcome\Desktop\Final Projects\Kavya\Code Files\resume-screening`  
**Parent Directory:** `c:\Users\Welcome\Desktop\Final Projects\Kavya`  

---

## 1. Executive Summary & Audit Scope

This document provides a complete inventory of all code assets, datasets, documentation, machine learning models, configuration artifacts, and research literature discovered across the project workspace. 

The primary objective of this audit is to conduct an evidence-based verification determining whether the physical implementation titled **"Multimodal Resume Intelligence & Screening Studio"** satisfies the academic requirements of the approved project abstract (*"Automated Resume-Screening and Candidate Ranking System Using BERT-based Contextual Embeddings"*), appropriately implements the methodological foundations established in the reference IEEE base paper (*"Multiview Job–Resume Matching With Contrastive Learning and LLM-Based Paraphrase Augmentation"*, IEEE Access 2026), and provides experimentally defensible innovations.

---

## 2. Document Discovery & Academic Context

The audit identified two primary research and specification documents located in the project's root hierarchy:

```
C:\Users\Welcome\Desktop\Final Projects\Kavya\
├── Automated_Resume_Screening ABSTRACT.pdf  (Approved Abstract, 4 pages, 216,340 bytes)
├── Automated_Resume_Screening IEEE.pdf      (IEEE Base Paper, 14 pages, 1,316,823 bytes)
└── Code Files\
    └── resume-screening\                   (Active Codebase Workspace)
```

### 2.1 Approved Project Abstract
- **Document Title:** *Automated Resume-Screening and Candidate Ranking System Using BERT-based Contextual Embeddings*
- **Page Count:** 4 Pages
- **Target Domain:** Automated Human Resource Management & Natural Language Processing
- **Approved Methodology Stated:**
  - Utilization of pre-trained `bert-base-uncased` from Hugging Face Transformers for contextual resume and JD representations.
  - Multi-format ingestion: PDF, DOCX, and TXT using PyPDF2, pdfminer, and NLTK preprocessing.
  - Cosine Similarity computation producing normalized similarity scores [0.0, 1.0].
  - Automated candidate ranking in descending order via a web-based UI.
  - Claimed Dataset & Baselines: Synthetic evaluation on 500 anonymized resumes and 50 job descriptions against TF-IDF and Word2Vec baselines.
  - Claimed Metrics: 89.9% F1-score and 0.45 seconds average processing time per resume.
  - Proposed Enhancements Mentioned: Bias detection, skill gap analysis, and OCR for scanned documents.

### 2.2 Reference IEEE Base Paper
- **Document Title:** *Multiview Job–Resume Matching With Contrastive Learning and LLM-Based Paraphrase Augmentation*
- **Journal & Citation:** IEEE Access, Vol. 14, pp. 106601–106614, Publication Date: 2 July 2026. DOI: `10.1109/ACCESS.2026.3709651`
- **Authors:** Helena Čeović, Klemo Vladimir (Member, IEEE), Goran Delač (Senior Member, IEEE), Marin Šilić (Senior Member, IEEE)
- **Affiliation:** University of Zagreb, Faculty of Electrical Engineering and Computing, Zagreb, Croatia.
- **Core Research Problem:** Mitigating lexical ambiguity, structural heterogeneity, and extreme label scarcity in person–job fit matching without introducing algorithmic demographic bias.
- **Methodological Framework:** Dual-encoder architecture utilizing multiview contrastive learning (InfoNCE loss + MSE paraphrase alignment loss) with hard-negative supervision (5 curated hard negatives per role), hierarchical Transformer field fusion, dynamic temporally decayed precomputed embeddings ($\gamma=0.5$), and LLM-based paraphrase augmentation.

---

## 3. Directory Topology & Codebase Inventory

The active codebase comprises an asynchronous Python/FastAPI backend, a React 18/TypeScript frontend, comprehensive pytest test suites, benchmark datasets, and offline multimodal test fixtures.

```
resume-screening/
├── .env.example
├── .gitignore
├── README.md
├── requirements.txt
├── backend/
│   ├── requirements.txt
│   ├── app/
│   │   ├── main.py
│   │   ├── api/
│   │   │   └── routes/
│   │   │       ├── __init__.py
│   │   │       ├── analytics.py
│   │   │       ├── candidates.py
│   │   │       ├── health.py
│   │   │       └── jobs.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── database.py
│   │   ├── models/
│   │   │   ├── candidate.py
│   │   │   └── job_profile.py
│   │   └── services/
│   │       ├── ingestion/
│   │       │   ├── resume_parser.py
│   │       │   └── video_transcriber.py
│   │       ├── multimodal/
│   │       │   ├── claim_verifier.py
│   │       │   ├── prosody_vision.py
│   │       │   └── sentiment_analyzer.py
│   │       ├── nlp/
│   │       │   ├── matcher.py
│   │       │   ├── preprocessor.py
│   │       │   └── skill_extractor.py
│   │       ├── ranking/
│   │       │   ├── fairness_audit.py
│   │       │   └── hybrid_scorer.py
│   │       └── reporting/
│   │           └── exporter.py
│   └── tests/
│       ├── test_api.py
│       ├── test_claim_verifier.py
│       ├── test_config_and_db.py
│       ├── test_ingestion_and_nlp.py
│       ├── test_matcher.py
│       ├── test_matching_and_multimodal.py
│       └── test_ranking_and_reporting.py
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── package-lock.json
│   ├── postcss.config.js
│   ├── tailwind.config.js
│   ├── vite.config.ts
│   ├── .env.example
│   ├── .env.production
│   └── src/
│       ├── App.tsx
│       ├── index.css
│       ├── main.tsx
│       ├── api/
│       │   └── client.ts
│       ├── components/
│       │   ├── CandidateDrawer.tsx
│       │   ├── CreateJobModal.tsx
│       │   ├── FairnessPanel.tsx
│       │   ├── LeaderboardTable.tsx
│       │   ├── Navbar.tsx
│       │   ├── SkillGapChart.tsx
│       │   └── UploadPanel.tsx
│       └── pages/
│           ├── DashboardPage.tsx
│           └── JobRubricPage.tsx
└── data/
    ├── sample_jds/
    │   ├── ai_engineer_jd.json
    │   ├── benchmark_25_jds.json
    │   ├── fullstack_developer_jd.json
    │   └── seed_25_jds.py
    ├── sample_resumes/
    │   ├── alex_rivera_fullstack.txt
    │   └── sarah_chen_ai_engineer.txt
    └── sample_videos/
        ├── fixtures_manifest.json
        ├── generate_fixtures.py
        └── README.md
```

---

## 4. Module Inventory & Line Metrics

| Component / File Path | Lines of Code | Primary Role & Responsibility |
|---|---|---|
| `backend/app/main.py` | 69 | FastAPI application initialization, CORS middleware, lifespan events, benchmark JD seeding |
| `backend/app/core/config.py` | 67 | 12-factor Pydantic-settings configuration, environment variables, model registry names |
| `backend/app/core/database.py` | 359 | Async Motor/MongoDB Atlas manager with zero-dependency offline `LocalJSONDatabase` fallback |
| `backend/app/models/candidate.py` | 118 | Pydantic data models for candidate profiles, contact info, multimodal analysis, evaluations |
| `backend/app/models/job_profile.py` | 88 | Pydantic data models for job postings, skill requirements, and customizable scoring weights |
| `backend/app/services/ingestion/resume_parser.py` | 362 | Multi-format resume parsing (`pypdf`, `fitz`, `docx`, `txt`), section segmentation, PII redaction |
| `backend/app/services/ingestion/video_transcriber.py` | 324 | Whisper ASR transcription engine with deterministic fixture and synthetic fallback modes |
| `backend/app/services/nlp/preprocessor.py` | 246 | Tokenizer, stopword removal, lemmatization, and protected technical acronym preserver |
| `backend/app/services/nlp/skill_extractor.py` | 334 | Categorized skill extraction across 6 domains, alias resolution, tenure regex extraction |
| `backend/app/services/nlp/matcher.py` | 288 | Sentence-transformers dense embeddings (`all-MiniLM-L6-v2`) with 384-d hash fallback, section-weighted cosine matching, skill-gap recommendations |
| `backend/app/services/multimodal/claim_verifier.py` | 184 | Cross-modal fact verifier comparing spoken interview assertions against written resume tenure/title |
| `backend/app/services/multimodal/prosody_vision.py` | 268 | Speech cadence (WPM), filler-word detection, vocal energy, pitch stability, and visual attention |
| `backend/app/services/multimodal/sentiment_analyzer.py` | 229 | Multilingual BERT transformer sentiment analysis with offline high-precision lexicon fallback |
| `backend/app/services/ranking/hybrid_scorer.py` | 218 | 5-component weighted composite scorecard, advisory-only recommendation, interview questions |
| `backend/app/services/ranking/fairness_audit.py` | 219 | Demographic proxy scrubber, pronoun/age redaction, statistical drift, threshold sensitivity audit |
| `backend/app/services/reporting/exporter.py` | 173 | CSV and JSON export serializer for candidate leaderboards, evaluation cards, fairness audits |
| `backend/app/api/routes/analytics.py` | 155 | API endpoints for candidate ranking leaderboard, statistical fairness audit, CSV/JSON export |
| `backend/app/api/routes/candidates.py` | 382 | Multipart resume/video upload endpoint, candidate CRUD, on-demand re-ranking |
| `backend/app/api/routes/health.py` | 26 | Root and API health check endpoint reporting active models, Atlas connectivity, fallback status |
| `backend/app/api/routes/jobs.py` | 88 | Job profile CRUD, dynamic rubric/weight patch endpoint |
| `backend/tests/test_api.py` | 174 | Integration tests for FastAPI endpoints, multipart upload, weight patching, health check |
| `backend/tests/test_claim_verifier.py` | 85 | Unit tests for cross-modal consistency, tenure inflation, and unbacked seniority flags |
| `backend/tests/test_config_and_db.py` | 103 | Unit tests for environment settings, local JSON database fallback CRUD, schema validation |
| `backend/tests/test_ingestion_and_nlp.py` | 162 | Unit tests for resume parsing, PII redaction, video fallback, protected terms, skill extraction |
| `backend/tests/test_matcher.py` | 108 | Unit tests for dense embedding properties, section weighting, full coverage scenarios |
| `backend/tests/test_matching_and_multimodal.py` | 152 | Unit tests for skill gap explainability, sentiment polarity, prosody extraction, claim matching |
| `backend/tests/test_ranking_and_reporting.py` | 199 | Unit tests for hybrid scoring, fairness demographic masking, batch distribution drift, exports |
| `frontend/src/App.tsx` | 39 | Top-level React component managing navigation, layout, footer, and global health state |
| `frontend/src/api/client.ts` | 275 | Typed Axios API client, TypeScript interfaces for jobs, evaluations, and multimodal metrics |
| `frontend/src/pages/DashboardPage.tsx` | 398 | Main recruitment studio interface managing job switching, candidate drawer, tabs, and export triggers |
| `frontend/src/pages/JobRubricPage.tsx` | 224 | Interactive weight and rubric tuning interface with live Recharts pie visualization |
| `frontend/src/components/CandidateDrawer.tsx` | 425 | Deep-drilldown drawer with 5 tabs: Scorecard, Skill Gap, Speech/Video Telemetry, Claims, Anonymized View |
| `frontend/src/components/LeaderboardTable.tsx` | 280 | Candidate ranking table with sorting, search, recommendation badges, and drawer opener |
| `frontend/src/components/FairnessPanel.tsx` | 215 | Statistical score distribution, spread, percentile charts, calibration drift alerts, threshold bars |
| `frontend/src/components/SkillGapChart.tsx` | 165 | Recharts radar and bar visualizer for candidate vs target job skill overlap |
| `frontend/src/components/UploadPanel.tsx` | 248 | Drag-and-drop resume and video upload dropzone with multi-stage progress telemetry |
| `frontend/src/components/CreateJobModal.tsx` | 230 | Modal dialog for creating new job profiles with custom skills and scoring weights |
| `data/sample_jds/seed_25_jds.py` | 185 | Automated database seeder populating 25 benchmark job descriptions across 6 technical categories |
| `data/sample_videos/generate_fixtures.py` | 66 | Utility script generating synthetic WAV and MP4 media stubs for zero-dependency offline testing |

---

## 5. Technology Stack & Runtime Dependencies

### 5.1 Backend Stack
- **Runtime:** Python 3.10+ (Verified on Python 3.14.6 x64 Windows)
- **Web Framework:** FastAPI 0.110.0+ / Starlette / Uvicorn ASGI
- **Data Modeling & Validation:** Pydantic v2.6.4, Pydantic-settings 2.2.1
- **Database Driver:** Motor 3.3.2 (AsyncIO MongoDB driver) with Certifi TLS/SSL
- **Database Fallback:** Custom `LocalJSONDatabase` supporting offline in-memory and file-persisted JSON operations
- **NLP & Document Parsing:** `pypdf` 4.1.0, `pymupdf` (`fitz`), `python-docx` 1.1.0, NLTK 3.8.1
- **Machine Learning & Embeddings:**
  - `sentence-transformers` 2.5.1 / `all-MiniLM-L6-v2` (384-dimensional dense semantic vectors)
  - PyTorch 2.2.1, Hugging Face Transformers 4.38.2 (`nlptown/bert-base-multilingual-uncased-sentiment`)
  - Deterministic 384-d n-gram hashing and lexicon rule-based fallback engines for offline execution
- **Speech & Multimodal:**
  - OpenAI Whisper (`openai-whisper` / `faster-whisper`), Wave, Librosa, OpenCV (`opencv-python`)
- **Testing:** Pytest 9.2.0, Pytest-asyncio 1.5.0, HTTPX 0.27.0

### 5.2 Frontend Stack
- **Framework:** React 18.2.0, TypeScript 5.4.2
- **Build Tool:** Vite 5.1.6
- **Styling:** Tailwind CSS 3.4.1, PostCSS 8.4.38, Autoprefixer
- **UI Components & Icons:** Lucide-react 0.359.0, Clsx, Tailwind-merge
- **Data Visualization:** Recharts 2.12.3 (Radar charts, Bar charts, Pie charts, Sensitivity progress bars)
- **HTTP Client:** Axios 1.6.8

---

## 6. Discovered Datasets & Benchmarks

1. **Benchmark Job Descriptions (`data/sample_jds/benchmark_25_jds.json`):**
   - 25 professionally formulated job profiles spanning 6 tech domains: AI/ML Engineering, Full-Stack/Backend, Cloud/DevOps, Data Science/Analytics, Cybersecurity, and Product/QA.
   - Includes predefined required skills, preferred skills, responsibilities, and rubric weights.
2. **Sample Candidate Resumes (`data/sample_resumes/`):**
   - `sarah_chen_ai_engineer.txt`: Senior Multimodal AI Engineer with 5+ years experience (Whisper, FastAPI, PyTorch, MongoDB).
   - `alex_rivera_fullstack.txt`: Senior Full-Stack Platform Engineer with 6+ years experience (React, TypeScript, FastAPI, Docker).
3. **Multimodal Media Fixtures (`data/sample_videos/fixtures_manifest.json`):**
   - Candidate video transcripts, speaking pace (WPM), sentiment polarity scores, presentation scores, and synthetic audio/video stub files.
4. **Missing Dataset Artifacts Noted:**
   - The approved abstract mentions evaluation on a synthetic dataset of **500 anonymized resumes and 50 job descriptions**. In the active codebase, 25 benchmark JDs and 2 full sample resumes are present as test fixtures; the full 500-resume benchmark dataset was not committed to the repository.

---

## 7. Execution Workflow

The end-to-end execution workflow operates as follows:
```
[User Resume (PDF/DOCX/TXT) + Optional Video (MP4/WEBM)]
                      │
                      ▼
            [FastAPI Backend Router]
          /api/v1/candidates/evaluate
                      │
         ┌────────────┴────────────┐
         ▼                         ▼
 [Resume Parser Service]    [Video Transcriber / Prosody]
  - Extract text via PyPDF   - Whisper Speech-to-Text
  - Section segmentation     - Pacing (WPM) & Fillers
  - PII Scrubbing (Demog)    - BERT / Lexicon Sentiment
         │                         │
         ▼                         ▼
 [NLP Semantic Matcher]     [Claim Verifier Service]
  - 384-d Dense Embedding    - Cross-modal fact alignment
  - Section-weighted cosine  - Tenure inflation detection
  - Skill gap analysis       - Unbacked title detection
         │                         │
         └────────────┬────────────┘
                      ▼
          [Hybrid Scorer Service]
    - 5-Component Weighted Scorecard
    - Advisory-Only Recommendation
    - Recruiter Interview Prompts
                      │
         ┌────────────┴────────────┐
         ▼                         ▼
[Fairness Auditor]          [Database Persistence]
 - Demographic Masking       - MongoDB Atlas / JSON Fallback
 - Batch Drift Monitoring    - Leaderboard & Evaluation Record
                      │
                      ▼
[Interactive React 18 / Vite Studio UI]
 - Leaderboard Sorting & Filters
 - 5-Tab Deep Drilldown Drawer
 - Dynamic Weight Rubric Editor
 - Fairness Sensitivity Charts
```

**Inventory Conclusion:** The repository contains an architecturally advanced, well-modularized codebase extending far beyond traditional resume screening.
