import json
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, HTTPException, Query, Response, status

from backend.app.core.config import settings
from backend.app.core.database import (
    COLLECTION_CANDIDATES,
    COLLECTION_JOBS,
    get_collection,
)
from backend.app.services.nlp.matcher import semantic_matcher
from backend.app.services.ranking.fairness_audit import fairness_auditor
from backend.app.services.reporting.exporter import reporting_exporter

router = APIRouter()
RESULTS_DIR = Path(__file__).resolve().parents[4] / "results"


@router.get("/leaderboard/{job_id}")
async def get_job_leaderboard(
    job_id: str,
    mode: str = Query("hybrid", pattern="^(hybrid|base)$"),
):
    """
    Returns ranked candidate leaderboard for a target Job Description.
    - mode='hybrid': ranks by enhanced composite hybrid fit score.
    - mode='base': ranks strictly by pure cosine(resume, JD) similarity in [0, 1].
    """
    jobs_col = get_collection(COLLECTION_JOBS)
    job_doc = await jobs_col.find_one({"job_id": job_id})
    if not job_doc:
        raise HTTPException(status_code=404, detail=f"Job Profile '{job_id}' not found")

    candidates_col = get_collection(COLLECTION_CANDIDATES)
    cursor = candidates_col.find({"evaluations.job_id": job_id})
    candidates_list = await cursor.to_list()

    leaderboard = []
    for cand in candidates_list:
        contact = cand.get("contact_info", {})
        multimodal = cand.get("multimodal_analysis") or {}

        target_eval = None
        for ev in cand.get("evaluations", []):
            if ev.get("job_id") == job_id:
                target_eval = ev
                break

        if not target_eval:
            continue

        sim_score = target_eval.get("similarity_score")
        if sim_score is None:
            sim_score = round(float(target_eval.get("overall_fit_score", 0.0)) / 100.0, 4)
        sim_score = round(max(0.0, min(1.0, float(sim_score))), 4)

        hybrid_score = float(target_eval.get("hybrid_fit_score", target_eval.get("overall_fit_score", 0.0)))
        effective_score = round(sim_score * 100.0, 1) if mode == "base" else hybrid_score

        skill_gap = target_eval.get("skill_gap", {})
        claims = target_eval.get("claim_verification") or {}
        has_multimodal = bool(
            multimodal and multimodal.get("analysis_mode") != "text_only"
        )

        leaderboard.append({
            "candidate_id": cand.get("candidate_id"),
            "candidate_name": contact.get("name", "Candidate"),
            "email": contact.get("email"),
            "ranking_mode": mode,
            "similarity_score": sim_score,
            "overall_fit_score": effective_score,
            "recommendation": target_eval.get("recommendation", "Review"),
            "is_advisory_only": True,
            "has_multimodal": has_multimodal,
            "embedding_backend": target_eval.get("embedding_backend", settings.EMBEDDING_BACKEND),
            "embedding_source": target_eval.get("embedding_source", "unknown"),
            "skill_coverage_pct": skill_gap.get("coverage_pct", 0.0),
            "matched_skills": skill_gap.get("matched_skills", []),
            "missing_required_skills": skill_gap.get("missing_required_skills", []),
            "speaking_pace": multimodal.get("speaking_pace") if has_multimodal else None,
            "sentiment_label": multimodal.get("sentiment_label") if has_multimodal else None,
            "credibility_score": claims.get("credibility_score") if (has_multimodal and claims) else None,
            "discrepancies_count": len(claims.get("potential_discrepancy", [])) if (has_multimodal and claims) else 0,
            "recruiter_executive_summary": target_eval.get("recruiter_executive_summary", ""),
        })

    # Sort descending by mode score (cosine similarity for 'base', hybrid score for 'hybrid')
    leaderboard.sort(
        key=lambda x: x["similarity_score"] if mode == "base" else x["overall_fit_score"],
        reverse=True,
    )

    for rank, item in enumerate(leaderboard, start=1):
        item["rank"] = rank

    return {
        "job_id": job_id,
        "job_title": job_doc.get("title", ""),
        "ranking_mode": mode,
        "active_embedding_backend": settings.EMBEDDING_BACKEND,
        "active_embedding_source": semantic_matcher.embedding_engine.embedding_source,
        "advisory_only": True,
        "total_candidates": len(leaderboard),
        "leaderboard": leaderboard,
    }


@router.get("/fairness/{job_id}")
async def get_fairness_audit(
    job_id: str,
    mode: str = Query("hybrid", pattern="^(hybrid|base)$"),
):
    """
    Computes statistical score distribution, spread, threshold-sensitivity rates,
    and calibration drift metrics across all candidates evaluated for the JD.
    """
    jobs_col = get_collection(COLLECTION_JOBS)
    job_doc = await jobs_col.find_one({"job_id": job_id})
    if not job_doc:
        raise HTTPException(status_code=404, detail=f"Job Profile '{job_id}' not found")

    candidates_col = get_collection(COLLECTION_CANDIDATES)
    cursor = candidates_col.find({"evaluations.job_id": job_id})
    candidates_list = await cursor.to_list()

    scores = []
    for cand in candidates_list:
        for ev in cand.get("evaluations", []):
            if ev.get("job_id") == job_id:
                if mode == "base" and ev.get("similarity_score") is not None:
                    scores.append(round(float(ev["similarity_score"]) * 100.0, 1))
                else:
                    scores.append(float(ev.get("hybrid_fit_score", ev.get("overall_fit_score", 0.0))))

    audit_report = fairness_auditor.audit_batch_distribution(scores)

    return {
        "job_id": job_id,
        "job_title": job_doc.get("title", ""),
        "ranking_mode": mode,
        "audit_report": audit_report.model_dump(),
    }


@router.get("/export/{job_id}")
async def export_job_report(
    job_id: str,
    format: str = Query("json", pattern="^(json|csv)$"),
    mode: str = Query("hybrid", pattern="^(hybrid|base)$"),
):
    """
    Exports ranked candidate shortlist and evaluation metrics as JSON or CSV download.
    """
    jobs_col = get_collection(COLLECTION_JOBS)
    job_doc = await jobs_col.find_one({"job_id": job_id})
    if not job_doc:
        raise HTTPException(status_code=404, detail=f"Job Profile '{job_id}' not found")

    candidates_col = get_collection(COLLECTION_CANDIDATES)
    cursor = candidates_col.find({"evaluations.job_id": job_id})
    candidates_list = await cursor.to_list()

    ranked_items = []
    for cand in candidates_list:
        for ev in cand.get("evaluations", []):
            if ev.get("job_id") == job_id:
                sim_score = ev.get("similarity_score")
                if sim_score is None:
                    sim_score = round(float(ev.get("overall_fit_score", 0.0)) / 100.0, 4)
                sim_score = round(max(0.0, min(1.0, float(sim_score))), 4)
                hybrid_score = float(ev.get("hybrid_fit_score", ev.get("overall_fit_score", 0.0)))
                eff_score = round(sim_score * 100.0, 1) if mode == "base" else hybrid_score

                eval_export = {
                    **ev,
                    "ranking_mode": mode,
                    "similarity_score": sim_score,
                    "overall_score": eff_score,
                }
                ranked_items.append({
                    "candidate_id": cand.get("candidate_id"),
                    "contact_info": cand.get("contact_info", {}),
                    "ranking_mode": mode,
                    "similarity_score": sim_score,
                    "embedding_source": ev.get("embedding_source", "unknown"),
                    "hybrid_evaluation": eval_export,
                    "multimodal_analysis": cand.get("multimodal_analysis", {}),
                    "overall_fit_score": eff_score,
                })

    ranked_items.sort(
        key=lambda x: x["similarity_score"] if mode == "base" else x.get("overall_fit_score", 0.0),
        reverse=True,
    )

    if format == "csv":
        csv_content = reporting_exporter.export_shortlist_csv(ranked_items)
        return Response(
            content=csv_content,
            media_type="text/csv",
            headers={"Content-Disposition": f"attachment; filename=shortlist_{job_id}_{mode}.csv"},
        )
    else:
        json_content = reporting_exporter.export_shortlist_json(ranked_items)
        return Response(
            content=json_content,
            media_type="application/json",
            headers={"Content-Disposition": f"attachment; filename=shortlist_{job_id}_{mode}.json"},
        )


def _read_result_json(filename: str) -> Optional[Dict[str, Any]]:
    path = RESULTS_DIR / filename
    if not path.exists():
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


@router.get("/results")
async def get_experiment_results():
    """
    Dynamically serves experiment artifacts from results/*.json
    so the Results dashboard never relies on hard-coded numbers.
    """
    return {
        "active_models": {
            "embedding_backend": settings.EMBEDDING_BACKEND,
            "embedding_source": semantic_matcher.embedding_engine.embedding_source,
            "is_embedding_fallback": semantic_matcher.embedding_engine.is_fallback,
        },
        "baselines": _read_result_json("baselines.json"),
        "multiview": _read_result_json("multiview.json"),
        "ablation": _read_result_json("ablation.json"),
        "enhancements": _read_result_json("enhancements.json"),
        "latency": _read_result_json("latency.json"),
    }
