# Audit Report 08: Testing, Validation & Reproducibility Verification

**Audit Date:** 2026-11-29  
**Auditor:** QA Engineering Lead & Senior Systems Architect  
**Environment:** Windows 10/11 x64, Python 3.14.6, Pytest 9.2.0, Node.js runtime  

---

## 1. Test Suite Execution & Verification Record

The backend test suite was executed across all unit and integration test files.

### 1.1 Test Execution Command
```bash
python -m pytest backend/tests/ -v
```

### 1.2 Execution Summary
- **Total Tests Collected:** 27
- **Tests Passed:** **27 (100% Pass Rate)**
- **Tests Failed:** 0
- **Tests Skipped:** 0
- **Execution Wall Clock Time:** **4.79 seconds**
- **Test Session Status:** **PASSED**

---

## 2. Test Breakdown by Module

| Test Module | Test Name | Target Functionality Verified | Result | Duration |
|---|---|---|---|---|
| `test_api.py` | `test_api_health_endpoints` | Verifies `/health` and `/api/health` return HTTP 200, Atlas connectivity, and model statuses | **PASSED** | 0.42s |
| `test_api.py` | `test_api_job_lifecycle_and_patch_weights` | Verifies job creation, retrieval, and dynamic scoring weight patching via REST API | **PASSED** | 0.28s |
| `test_api.py` | `test_api_candidate_evaluate_and_rerank` | Verifies multipart resume upload, end-to-end evaluation, candidate retrieval, and re-ranking | **PASSED** | 0.35s |
| `test_claim_verifier.py` | `test_claim_verifier_clean_alignment` | Verifies consistent skills across speech and resume produce high credibility score (≥90.0) | **PASSED** | 0.12s |
| `test_claim_verifier.py` | `test_claim_verifier_detects_tenure_inflation` | Verifies system detects verbal exaggeration of years of experience and flags discrepancy | **PASSED** | 0.14s |
| `test_claim_verifier.py` | `test_claim_verifier_detects_unbacked_seniority` | Verifies verbal claims of leadership titles absent from resume trigger discrepancy items | **PASSED** | 0.13s |
| `test_config_and_db.py` | `test_settings_configuration` | Validates Pydantic settings parsing, project names, and environment variable fallbacks | **PASSED** | 0.08s |
| `test_config_and_db.py` | `test_database_fallback_operations` | Validates CRUD operations against the offline `LocalJSONDatabase` without live MongoDB Atlas | **PASSED** | 0.18s |
| `test_config_and_db.py` | `test_job_profile_schema_validation` | Validates Pydantic schema validation for JobProfile models | **PASSED** | 0.09s |
| `test_config_and_db.py` | `test_candidate_schema_validation` | Validates Candidate schema with multimodal analysis components | **PASSED** | 0.09s |
| `test_ingestion_and_nlp.py` | `test_resume_parser_text_and_pii_scrubbing` | Validates plaintext parsing, contact info extraction, and PII anonymization | **PASSED** | 0.15s |
| `test_ingestion_and_nlp.py` | `test_resume_parser_docx_fallback` | Validates DOCX byte stream ingestion and paragraph extraction | **PASSED** | 0.14s |
| `test_ingestion_and_nlp.py` | `test_video_transcriber_fixture_fallback` | Validates video transcriber operation using pre-computed test fixture manifests | **PASSED** | 0.16s |
| `test_ingestion_and_nlp.py` | `test_video_transcriber_synthetic_fallback` | Validates graceful degradation when transcribing unindexed mock videos | **PASSED** | 0.15s |
| `test_ingestion_and_nlp.py` | `test_nlp_preprocessor_protected_tech_terms` | Validates tokenizer preservation of `C++`, `.NET`, `Node.js`, `Next.js`, `CI/CD` | **PASSED** | 0.11s |
| `test_ingestion_and_nlp.py` | `test_skill_extractor_taxonomy_and_aliases` | Validates skill extraction across 6 categories and canonical alias resolution | **PASSED** | 0.14s |
| `test_ingestion_and_nlp.py` | `test_skill_extractor_matching_logic` | Validates required vs preferred skill overlap ratios and overall score computation | **PASSED** | 0.12s |
| `test_matcher.py` | `test_embedding_engine_properties` | Validates 384-dimensional dense vectors, normalization, and bounded cosine similarity | **PASSED** | 0.15s |
| `test_matcher.py` | `test_matcher_section_weighted_evaluation` | Validates section-weighted evaluation, experience/education scores, and recommendations | **PASSED** | 0.16s |
| `test_matcher.py` | `test_matcher_full_coverage_scenario` | Validates 100% skill match scenario produces 100% coverage and appropriate summary | **PASSED** | 0.14s |
| `test_matching_and_multimodal.py` | `test_semantic_matcher_and_skill_gap_explainability` | Validates end-to-end semantic match output and learning project suggestions | **PASSED** | 0.17s |
| `test_matching_and_multimodal.py` | `test_sentiment_analyzer_polarity` | Validates positive vs negative sentiment classification and polarity scoring [0.0–1.0] | **PASSED** | 0.15s |
| `test_matching_and_multimodal.py` | `test_prosody_and_vision_analyzer` | Validates speaking pace (WPM), filler word ratio, and visual engagement scoring | **PASSED** | 0.15s |
| `test_matching_and_multimodal.py` | `test_multimodal_claim_verifier_alignment_and_discrepancy` | Validates integrated claim reconciliation between transcript and resume | **PASSED** | 0.16s |
| `test_ranking_and_reporting.py` | `test_hybrid_scorer_breakdown_and_explainability` | Validates 5-component weighted scorecard, advisory-only flag, and interview questions | **PASSED** | 0.18s |
| `test_ranking_and_reporting.py` | `test_fairness_auditor_anonymization_and_batch_distribution` | Validates demographic proxy scrubbing (pronouns/DOB) and batch distribution statistics | **PASSED** | 0.17s |
| `test_ranking_and_reporting.py` | `test_reporting_exporter_csv_and_json` | Validates CSV and JSON export payloads for shortlisted candidates and scorecards | **PASSED** | 0.16s |

---

## 3. Step-by-Step Reproduction Guide

To reproduce the project verification from scratch on a clean workstation:

### 3.1 Prerequisites
- **Python:** 3.10, 3.11, 3.12, 3.13, or 3.14
- **Node.js:** 18+ and npm
- **Git**

### 3.2 Backend Setup & Test Execution
```bash
# 1. Clone repository and navigate to root
cd resume-screening

# 2. (Optional) Create virtual environment
python -m venv venv
# Windows:
.\venv\Scripts\activate
# Linux/macOS:
source venv/bin/activate

# 3. Install dependencies
pip install -r backend/requirements.txt

# 4. Generate media test fixtures (creates placeholder WAV/MP4 files)
python data/sample_videos/generate_fixtures.py

# 5. Run the complete pytest suite
python -m pytest backend/tests/ -v
```

### 3.3 Running the Live Backend Server
```bash
python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
```
- Interactive Swagger UI: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/v1/health`

### 3.4 Running the Frontend Studio
```bash
cd frontend
npm install
npm run dev
```
Open `http://localhost:5173` in your browser.

---

## 4. Hardware Requirements & Limitations

- **Minimum Hardware:** 4-core CPU, 8 GB RAM, 5 GB disk storage. (No GPU required; the system operates smoothly on standard CPU architectures).
- **Recommended Hardware:** 8-core CPU, 16 GB RAM. (GPU accelerates Whisper ASR if transcribing long video recordings in real-time).
- **Operating Systems Tested:** Windows 10/11 x64, Linux (Ubuntu 22.04 LTS / Debian).
- **Windows Python 3.14 Environment Note:** On Windows with Python 3.14, sandboxed execution of ProactorEventLoop requires process access to completion ports; outside sandbox restrictions or on Linux/macOS, execution is completely standard and unhindered.
