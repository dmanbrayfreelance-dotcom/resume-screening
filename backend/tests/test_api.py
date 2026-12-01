import io
import json
import pytest
from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.core.database import db_manager


@pytest.fixture(scope="module")
def client():
    """Provides a TestClient instance with pre-initialized fallback database."""
    # Ensure local fallback storage is active for testing
    db_manager._activate_fallback()
    with TestClient(app) as test_client:
        yield test_client


def test_api_health_endpoints(client):
    """Verify root /health and /api/health return status, Atlas connectivity, and model modes."""
    # Root /health
    res_root = client.get("/health")
    assert res_root.status_code == 200
    data_root = res_root.json()
    assert data_root["status"] == "healthy"
    assert data_root["mongodb_atlas_connectivity"] in ["fallback", "connected"]
    assert "active_models" in data_root

    # API v1 /api/health
    res_api = client.get("/api/health")
    assert res_api.status_code == 200
    api_data = res_api.json()
    assert api_data["status"] == "healthy"
    assert api_data["active_models"]["embedding_source"] == "hash_fallback"
    assert api_data["fallback_modes"]["is_embedding_fallback"] is True


def test_api_job_lifecycle_and_patch_weights(client):
    """Test creating a JD with custom weights, retrieving it, and patching scoring weights."""
    job_payload = {
        "title": "Senior AI Screening Lead",
        "department": "Talent Intelligence",
        "description": "Architect multimodal candidate screening pipelines using Whisper and FastAPI.",
        "required_skills": ["Python", "FastAPI", "Whisper", "PyTorch", "Docker"],
        "preferred_skills": ["MongoDB", "Kubernetes"],
        "scoring_weights": {
            "skill_match": 0.35,
            "experience_match": 0.25,
            "multimodal_presentation": 0.15,
            "sentiment_engagement": 0.10,
            "claim_credibility": 0.15,
        },
    }

    # 1. Create Job
    create_res = client.post("/api/jobs/", json=job_payload)
    assert create_res.status_code == 201
    created_job = create_res.json()
    job_id = created_job["job_id"]
    assert created_job["title"] == "Senior AI Screening Lead"

    # 2. Get Job
    get_res = client.get(f"/api/jobs/{job_id}")
    assert get_res.status_code == 200
    assert get_res.json()["job_id"] == job_id

    # 3. Patch Weights
    new_weights = {
        "skill_match": 0.50,
        "experience_match": 0.20,
        "multimodal_presentation": 0.10,
        "sentiment_engagement": 0.10,
        "claim_credibility": 0.10,
    }
    patch_res = client.patch(f"/api/jobs/{job_id}/weights", json=new_weights)
    assert patch_res.status_code == 200
    patched_job = patch_res.json()
    assert patched_job["scoring_weights"]["skill_match"] == 0.50


def test_api_candidate_evaluate_and_rerank(client):
    """Test full multipart evaluation endpoint, candidate retrieval, and re-ranking."""
    # 1. Create target job
    job_res = client.post(
        "/api/jobs/",
        json={
            "title": "Full-Stack AI Developer",
            "description": "Build high-throughput FastAPI and React recruitment tools.",
            "required_skills": ["Python", "FastAPI", "React", "TypeScript", "Docker"],
            "preferred_skills": ["MongoDB", "Whisper"],
        },
    )
    assert job_res.status_code == 201
    job_id = job_res.json()["job_id"]

    # 2. Multipart candidate resume upload
    sample_resume_content = (
        "SARAH DEV\n"
        "sarah.dev@example.com | (555) 019-2834 | New York, NY\n"
        "LinkedIn: linkedin.com/in/sarah-dev\n\n"
        "SUMMARY\n"
        "Full-Stack Developer with 4 years building FastAPI services and React interfaces.\n\n"
        "TECHNICAL SKILLS\n"
        "Python, FastAPI, React, TypeScript, Docker, MongoDB\n\n"
        "EXPERIENCE\n"
        "Software Engineer at CloudScale (2020 - Present)\n"
        "- Engineered microservices handling candidate data.\n"
    )

    resume_file = ("resume.txt", io.BytesIO(sample_resume_content.encode("utf-8")), "text/plain")

    form_data = {
        "job_id": job_id,
        "name": "Sarah Dev",
        "email": "sarah.dev@example.com",
    }

    eval_res = client.post(
        "/api/candidates/evaluate",
        data=form_data,
        files={"resume_file": resume_file},
    )
    assert eval_res.status_code == 201
    eval_data = eval_res.json()
    candidate_id = eval_data["candidate_id"]

    assert 0.0 < eval_data["overall_fit_score"] <= 100.0
    assert eval_data["is_advisory_only"] is True
    assert eval_data["has_multimodal"] is False
    assert eval_data["embedding_source"] == "hash_fallback"
    assert "multimodal_presentation" not in eval_data["components"]
    assert sum(c["weight"] for c in eval_data["components"].values()) == pytest.approx(1.0, abs=1e-4)
    assert "skill_gap" in eval_data
    assert "anonymized_view" in eval_data

    # 3. Retrieve Candidate
    get_cand = client.get(f"/api/candidates/{candidate_id}")
    assert get_cand.status_code == 200
    assert get_cand.json()["candidate_id"] == candidate_id

    # 4. Patch Job weights and re-rank candidates
    client.patch(
        f"/api/jobs/{job_id}/weights",
        json={"skill_match": 0.60, "experience_match": 0.20, "multimodal_presentation": 0.10, "sentiment_engagement": 0.05, "claim_credibility": 0.05},
    )
    rerank_res = client.post(f"/api/candidates/re-rank/{job_id}")
    assert rerank_res.status_code == 200
    reranked_list = rerank_res.json()
    assert len(reranked_list) >= 1
    assert reranked_list[0]["candidate_id"] == candidate_id

    # 5. Analytics Leaderboard (both hybrid and pure-BERT base mode)
    leaderboard_res = client.get(f"/api/analytics/leaderboard/{job_id}")
    assert leaderboard_res.status_code == 200
    lb_data = leaderboard_res.json()
    assert lb_data["ranking_mode"] == "hybrid"
    assert lb_data["total_candidates"] >= 1
    assert lb_data["leaderboard"][0]["rank"] == 1
    assert 0.0 <= lb_data["leaderboard"][0]["similarity_score"] <= 1.0

    lb_base_res = client.get(f"/api/analytics/leaderboard/{job_id}?mode=base")
    assert lb_base_res.status_code == 200
    lb_base = lb_base_res.json()
    assert lb_base["ranking_mode"] == "base"
    assert 0.0 <= lb_base["leaderboard"][0]["similarity_score"] <= 1.0

    # 6. Analytics Fairness Audit
    fairness_res = client.get(f"/api/analytics/fairness/{job_id}")
    assert fairness_res.status_code == 200
    fairness_data = fairness_res.json()
    assert "audit_report" in fairness_data
    assert fairness_data["audit_report"]["advisory_compliance_passed"] is True

    # 7. Analytics Export CSV
    export_csv_res = client.get(f"/api/analytics/export/{job_id}?format=csv")
    assert export_csv_res.status_code == 200
    assert "text/csv" in export_csv_res.headers.get("content-type", "")
    assert "Candidate ID" in export_csv_res.text

    # 8. Analytics Export JSON
    export_json_res = client.get(f"/api/analytics/export/{job_id}?format=json")
    assert export_json_res.status_code == 200
    assert "application/json" in export_json_res.headers.get("content-type", "")
    parsed_export = export_json_res.json()
    assert len(parsed_export) >= 1

    # 9. Clean up candidate
    del_cand = client.delete(f"/api/candidates/{candidate_id}")
    assert del_cand.status_code == 204


def test_api_upload_validation_and_size_limits(client, monkeypatch):
    """Verify invalid extensions, MIME types, empty files, and oversized uploads return 400/413."""
    from backend.app.core.config import settings

    job_res = client.post(
        "/api/jobs/",
        json={
            "title": "Upload Validation Test Job",
            "description": "Test upload constraints",
            "required_skills": ["Python"],
        },
    )
    job_id = job_res.json()["job_id"]

    # Bad extension -> 400
    res_ext = client.post(
        "/api/candidates/evaluate",
        data={"job_id": job_id},
        files={"resume_file": ("malware.exe", io.BytesIO(b"MZ"), "application/octet-stream")},
    )
    assert res_ext.status_code == 400

    # Bad MIME type -> 400
    res_mime = client.post(
        "/api/candidates/evaluate",
        data={"job_id": job_id},
        files={"resume_file": ("resume.pdf", io.BytesIO(b"%PDF-1.4 test"), "image/png")},
    )
    assert res_mime.status_code == 400

    # Empty file -> 400
    res_empty = client.post(
        "/api/candidates/evaluate",
        data={"job_id": job_id},
        files={"resume_file": ("resume.txt", io.BytesIO(b""), "text/plain")},
    )
    assert res_empty.status_code == 400

    # Oversized resume -> 413
    monkeypatch.setattr(settings, "MAX_RESUME_SIZE_MB", 1)
    oversized = b"x" * (1024 * 1024 + 10)
    res_big = client.post(
        "/api/candidates/evaluate",
        data={"job_id": job_id},
        files={"resume_file": ("big.txt", io.BytesIO(oversized), "text/plain")},
    )
    assert res_big.status_code == 413


def test_api_admin_token_protection(client, monkeypatch):
    """Verify ADMIN_API_KEY protects write/DELETE endpoints when configured."""
    from backend.app.core.config import settings

    monkeypatch.setattr(settings, "ADMIN_API_KEY", "test-secret-token")

    # GET remains public
    res_get = client.get("/api/jobs/")
    assert res_get.status_code == 200

    # POST without token -> 401
    res_no_auth = client.post(
        "/api/jobs/",
        json={"title": "Protected Job", "description": "Should require token"},
    )
    assert res_no_auth.status_code == 401

    # POST with wrong token -> 401
    res_bad_auth = client.post(
        "/api/jobs/",
        json={"title": "Protected Job", "description": "Should require token"},
        headers={"X-API-Key": "wrong"},
    )
    assert res_bad_auth.status_code == 401

    # POST with valid X-API-Key -> 201
    res_ok = client.post(
        "/api/jobs/",
        json={"title": "Protected Job", "description": "Authorized"},
        headers={"X-API-Key": "test-secret-token"},
    )
    assert res_ok.status_code == 201
    created_id = res_ok.json()["job_id"]

    # DELETE without token -> 401, with Bearer token -> 204
    assert client.delete(f"/api/jobs/{created_id}").status_code == 401
    assert (
        client.delete(
            f"/api/jobs/{created_id}",
            headers={"Authorization": "Bearer test-secret-token"},
        ).status_code
        == 204
    )


def test_api_opt_in_multimodal_and_results_endpoint(client):
    """Verify multimodal analysis is strictly opt-in and /analytics/results serves artifacts."""
    job_res = client.post(
        "/api/jobs/",
        json={
            "title": "Multimodal Opt-In Test Role",
            "description": "Python FastAPI engineer.",
            "required_skills": ["Python", "FastAPI"],
        },
    )
    assert job_res.status_code == 201
    job_id = job_res.json()["job_id"]

    resume_bytes = b"ALEX OPT\nSUMMARY\n5 years Python and FastAPI backend engineer.\nSKILLS\nPython, FastAPI\n"

    # 1. Video attached WITHOUT opt-in -> multimodal skipped
    r_no_opt = client.post(
        "/api/candidates/evaluate",
        data={"job_id": job_id, "ranking_mode": "base", "enable_multimodal": "false"},
        files={
            "resume_file": ("alex.txt", io.BytesIO(resume_bytes), "text/plain"),
            "video_file": ("interview.wav", io.BytesIO(b"RIFFdemo"), "audio/wav"),
        },
    )
    assert r_no_opt.status_code == 201
    d_no = r_no_opt.json()
    assert d_no["ranking_mode"] == "base"
    assert d_no["multimodal_opted_in"] is False
    assert d_no["has_multimodal"] is False
    assert d_no["claim_verification"] is None
    assert 0.0 <= d_no["similarity_score"] <= 1.0

    # 2. Export in base mode includes mode & similarity columns
    exp_csv = client.get(f"/api/analytics/export/{job_id}?format=csv&mode=base")
    assert exp_csv.status_code == 200
    assert "Ranking Mode" in exp_csv.text
    assert "Similarity Score (0-1)" in exp_csv.text

    # 3. Dynamic /api/analytics/results endpoint
    res_results = client.get("/api/analytics/results")
    assert res_results.status_code == 200
    payload = res_results.json()
    assert "active_models" in payload
    assert "embedding_backend" in payload["active_models"]

    # 4. Video WITH explicit opt-in -> multimodal runs cleanly
    r_yes_opt = client.post(
        "/api/candidates/evaluate",
        data={
            "job_id": job_id,
            "ranking_mode": "hybrid",
            "enable_multimodal": "true",
            "enable_prosody_sentiment": "true",
            "enable_claim_verification": "true",
        },
        files={
            "resume_file": ("alex2.txt", io.BytesIO(resume_bytes), "text/plain"),
            "video_file": ("interview.wav", io.BytesIO(b"RIFFdemo"), "audio/wav"),
        },
    )
    assert r_yes_opt.status_code == 201
    d_yes = r_yes_opt.json()
    assert d_yes["multimodal_opted_in"] is True
    assert d_yes["has_multimodal"] is True
    assert d_yes["claim_verification"] is not None

    # 5. Leaderboard comparison in both modes for multiple candidates
    lb_hybrid = client.get(f"/api/analytics/leaderboard/{job_id}?mode=hybrid")
    lb_base = client.get(f"/api/analytics/leaderboard/{job_id}?mode=base")
    assert lb_hybrid.status_code == 200
    assert lb_base.status_code == 200
    assert lb_hybrid.json()["ranking_mode"] == "hybrid"
    assert lb_base.json()["ranking_mode"] == "base"
    assert len(lb_hybrid.json()["leaderboard"]) == 2
    assert lb_hybrid.json()["leaderboard"][0]["rank"] == 1
    assert lb_base.json()["leaderboard"][0]["rank"] == 1

    # 6. Missing JD error cases -> 404
    r_missing = client.post(
        "/api/candidates/evaluate",
        data={"job_id": "jd-nonexistent-999"},
        files={"resume_file": ("alex.txt", io.BytesIO(resume_bytes), "text/plain")},
    )
    assert r_missing.status_code == 404
    assert client.get("/api/analytics/leaderboard/jd-nonexistent-999").status_code == 404

    client.delete(f"/api/candidates/{d_no['candidate_id']}")
    client.delete(f"/api/candidates/{d_yes['candidate_id']}")
    client.delete(f"/api/jobs/{job_id}")

