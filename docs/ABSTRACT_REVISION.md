# Abstract Revision Note (Engineering Stack & Pending Experimental Updates)

> Note: Measured F1, MAP, nDCG, and latency figures from our 500-resume × 50-JD benchmark will be inserted into this revision note in **Phase 8** after Phases 3–6 complete.

## Architectural Decision: FastAPI vs. Flask / Django
The approved abstract mentions **Flask / Django** as the Python backend framework. In our final implementation, we selected **FastAPI** (ASGI) for the following engineering reasons:
1. **Asynchronous I/O Support:** FastAPI natively supports `async`/`await` endpoints, aligning directly with our async `motor` MongoDB Atlas driver and non-blocking multipart file uploads (`resume_file` + `video_file`).
2. **Automatic Schema Validation & Documentation:** FastAPI integrates Pydantic v2 (`JobProfile`, `ScoringWeights`, `Candidate`) for strict request/response validation and automatically generates interactive Swagger/OpenAPI documentation at `/docs`.
3. **Lightweight API Performance:** Compared to synchronous Flask or monolithic Django (whose built-in ORM/admin targets relational SQL workflows rather than NoSQL + ML inference), FastAPI provides lower request overhead and clean dependency injection (e.g., `require_admin_token`).

## Embedding Backend Selection (`EMBEDDING_BACKEND`)
- **`bert`** (`bert-base-uncased`, 768-d mean-pooled): Matches the approved abstract and IEEE base paper backbone.
- **`minilm`** (`sentence-transformers/all-MiniLM-L6-v2`, 384-d): Lightweight distilled BERT-family model selected for low-latency CPU deployment.
- **`finetuned`**: Multiview contrastive model reproduced from Čeović et al. (Phase 5).
