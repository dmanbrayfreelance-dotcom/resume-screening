import logging
import os
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from backend.app.core.config import settings
from backend.app.core.database import (
    COLLECTION_CANDIDATES,
    COLLECTION_EVALUATIONS,
    COLLECTION_JOBS,
    get_collection,
)
from backend.app.core.security import require_admin_token
from backend.app.services.ingestion.resume_parser import resume_parser
from backend.app.services.ingestion.video_transcriber import video_transcriber
from backend.app.services.nlp.matcher import semantic_matcher
from backend.app.services.nlp.skill_extractor import skill_extractor
from backend.app.services.multimodal.claim_verifier import ClaimVerificationResult, claim_verifier
from backend.app.services.multimodal.prosody_vision import ProsodyVisionResult, prosody_vision
from backend.app.services.multimodal.sentiment_analyzer import (
    SentimentAnalysisResult,
    sentiment_analyzer,
)
from backend.app.services.ranking.fairness_audit import fairness_auditor
from backend.app.services.ranking.hybrid_scorer import hybrid_scorer

logger = logging.getLogger("app.api.routes.candidates")
router = APIRouter()

ALLOWED_RESUME_EXTENSIONS = {".pdf", ".docx", ".doc", ".txt", ".md"}
ALLOWED_RESUME_MIMES = {
    "application/pdf",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "application/msword",
    "text/plain",
    "text/markdown",
    "application/octet-stream",
}
ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".webm", ".mov", ".mkv", ".wav"}
ALLOWED_VIDEO_MIMES = {
    "video/mp4",
    "video/webm",
    "video/quicktime",
    "video/x-matroska",
    "audio/wav",
    "audio/x-wav",
    "application/octet-stream",
}


async def _read_validated_upload(
    upload: UploadFile,
    allowed_extensions: set[str],
    allowed_mimes: set[str],
    max_bytes: int,
    label: str,
) -> bytes:
    """Validates filename extension, MIME type, non-empty content, and max byte size."""
    filename = upload.filename or ""
    ext = Path(filename).suffix.lower()
    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported {label} file extension '{ext or 'none'}'. "
                f"Allowed: {sorted(allowed_extensions)}."
            ),
        )

    content_type = (upload.content_type or "").split(";")[0].strip().lower()
    if content_type and content_type not in allowed_mimes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported {label} MIME type '{content_type}'.",
        )

    chunks: List[bytes] = []
    total = 0
    chunk_size = 1024 * 1024  # 1 MB chunks
    while True:
        chunk = await upload.read(chunk_size)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            max_mb = max_bytes // (1024 * 1024)
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"{label.capitalize()} file exceeds maximum allowed size of {max_mb} MB.",
            )
        chunks.append(chunk)

    if total == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Uploaded {label} file is empty.",
        )
    return b"".join(chunks)


@router.get("/", response_model=List[Dict[str, Any]])
async def list_candidates(job_id: Optional[str] = None, status_filter: Optional[str] = None):
    """Retrieve all candidate profiles with optional job_id or status filters."""
    col = get_collection(COLLECTION_CANDIDATES)
    query: Dict[str, Any] = {}
    if status_filter:
        query["status"] = status_filter
    if job_id:
        query["evaluations.job_id"] = job_id

    cursor = col.find(query)
    candidates = await cursor.to_list()
    return candidates


@router.get("/{candidate_id}", response_model=Dict[str, Any])
async def get_candidate(candidate_id: str):
    """Retrieve candidate profile by ID."""
    col = get_collection(COLLECTION_CANDIDATES)
    doc = await col.find_one({"candidate_id": candidate_id})
    if not doc:
        raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found")
    return doc


@router.delete(
    "/{candidate_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    dependencies=[Depends(require_admin_token)],
)
async def delete_candidate(candidate_id: str):
    """Delete candidate profile and associated evaluations."""
    col_c = get_collection(COLLECTION_CANDIDATES)
    col_e = get_collection(COLLECTION_EVALUATIONS)

    res = await col_c.delete_one({"candidate_id": candidate_id})
    if res.deleted_count == 0:
        raise HTTPException(status_code=404, detail=f"Candidate '{candidate_id}' not found")

    await col_e.delete_one({"candidate_id": candidate_id})
    return None


@router.post(
    "/evaluate",
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(require_admin_token)],
)
async def evaluate_candidate(
    job_id: str = Form(..., description="Target Job Profile ID"),
    resume_file: UploadFile = File(..., description="Candidate resume PDF/DOCX/TXT"),
    video_file: Optional[UploadFile] = File(None, description="Optional MP4/WEBM video resume"),
    ranking_mode: str = Form("hybrid", description="'hybrid' (enhanced) or 'base' (pure cosine 0-1)"),
    enable_multimodal: bool = Form(
        False,
        description="Explicit opt-in to enable optional video prosody/sentiment and claim verification",
    ),
    enable_prosody_sentiment: bool = Form(
        True, description="Include prosody & sentiment scoring when enable_multimodal=True"
    ),
    enable_claim_verification: bool = Form(
        True, description="Include cross-modal claim verification when enable_multimodal=True"
    ),
    name: Optional[str] = Form(None),
    email: Optional[str] = Form(None),
    phone: Optional[str] = Form(None),
    location: Optional[str] = Form(None),
):
    """
    End-to-end multimodal screening endpoint:
    Validates uploads, parses resume, extracts skills, optionally processes video interview,
    computes pure semantic 0-1 similarity alongside unified hybrid scoring.
    """
    normalized_mode = ranking_mode.strip().lower()
    if normalized_mode not in {"hybrid", "base"}:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="ranking_mode must be 'hybrid' or 'base'.",
        )
    # 1. Verify Job Profile
    jobs_col = get_collection(COLLECTION_JOBS)
    job_doc = await jobs_col.find_one({"job_id": job_id})
    if not job_doc:
        raise HTTPException(
            status_code=404,
            detail=f"Target Job Profile '{job_id}' does not exist. Please create JD first.",
        )

    # 2. Validate & Parse Resume
    resume_bytes = await _read_validated_upload(
        resume_file,
        allowed_extensions=ALLOWED_RESUME_EXTENSIONS,
        allowed_mimes=ALLOWED_RESUME_MIMES,
        max_bytes=settings.max_resume_size_bytes,
        label="resume",
    )
    parsed_resume = resume_parser.parse(resume_bytes, filename=resume_file.filename)

    contact_info = parsed_resume.contact_info.model_dump()
    if name:
        contact_info["name"] = name
    if email:
        contact_info["email"] = email
    if phone:
        contact_info["phone"] = phone
    if location:
        contact_info["location"] = location

    candidate_name = contact_info.get("name") or "Candidate"
    candidate_id = f"cand-{uuid.uuid4().hex[:8]}"

    # 3. Extract Skills from written resume
    resume_skills_extracted = skill_extractor.extract_skills(parsed_resume.raw_text)
    candidate_skills = resume_skills_extracted.all_skills

    # 4. Optional Opt-In Video Interview Processing
    has_video_upload = bool(video_file is not None and video_file.filename)
    has_video = bool(has_video_upload and enable_multimodal)
    if has_video_upload and not enable_multimodal:
        logger.info(
            f"Video file uploaded for {candidate_id} without opt-in enable_multimodal=True; "
            "skipping prosody/sentiment and claim verification."
        )

    temp_video_path = None
    transcription_result = None
    sentiment_result: Optional[SentimentAnalysisResult] = None
    prosody_result: Optional[ProsodyVisionResult] = None
    claim_result: Optional[ClaimVerificationResult] = None
    transcript_text = ""

    if has_video and video_file is not None:
        video_bytes = await _read_validated_upload(
            video_file,
            allowed_extensions=ALLOWED_VIDEO_EXTENSIONS,
            allowed_mimes=ALLOWED_VIDEO_MIMES,
            max_bytes=settings.max_video_size_bytes,
            label="video",
        )
        suffix = Path(video_file.filename or "interview.mp4").suffix or ".mp4"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(video_bytes)
            temp_video_path = Path(tmp.name)

        try:
            transcription_result = video_transcriber.transcribe(
                temp_video_path, candidate_id=candidate_id
            )
            transcript_text = transcription_result.transcript
            if enable_prosody_sentiment:
                sentiment_result = sentiment_analyzer.analyze(transcript_text)
                prosody_result = prosody_vision.analyze(
                    transcript_text=transcript_text,
                    duration_seconds=transcription_result.duration_seconds,
                    audio_path=transcription_result.audio_wav_path,
                    video_path=temp_video_path,
                )
            if enable_claim_verification:
                claim_result = claim_verifier.verify_claims(
                    resume_text=parsed_resume.raw_text,
                    video_transcript=transcript_text,
                    known_resume_skills=candidate_skills,
                )
        finally:
            if temp_video_path and temp_video_path.exists():
                try:
                    os.remove(temp_video_path)
                except Exception:
                    pass

    # 5. Semantic Matching against Job Description (both pure 0-1 cosine and section-weighted)
    sections_dict = parsed_resume.sections.model_dump()
    sections_dict["raw_text"] = parsed_resume.raw_text

    pure_semantic = semantic_matcher.evaluate_pure_semantic(
        resume_text=parsed_resume.raw_text,
        jd_data=job_doc,
    )
    semantic_result = semantic_matcher.evaluate_match(
        candidate_sections=sections_dict,
        candidate_skills=candidate_skills,
        jd_data=job_doc,
        scoring_weights=job_doc.get("scoring_weights"),
    )

    # 6. Hybrid Ranking Synthesis (renormalizes text weights if has_video=False)
    hybrid_score = hybrid_scorer.score_candidate(
        candidate_name=candidate_name,
        job_title=job_doc.get("title", "Target Role"),
        semantic_match=semantic_result,
        sentiment=sentiment_result,
        prosody=prosody_result,
        claim_verification=claim_result,
        custom_weights=job_doc.get("scoring_weights"),
    )

    effective_fit_score = (
        pure_semantic["overall_fit_score"]
        if normalized_mode == "base"
        else hybrid_score.overall_score
    )

    # 7. Anonymized Fairness View
    multimodal_summary_for_fairness = (
        {
            "transcript": transcript_text,
            "speaking_pace": prosody_result.speaking_pace,
            "words_per_minute": prosody_result.words_per_minute,
            "sentiment_label": sentiment_result.label,
            "confidence_score": prosody_result.overall_presentation_score,
        }
        if has_video and prosody_result and sentiment_result
        else {}
    )
    cand_dict = {
        "candidate_id": candidate_id,
        "contact_info": contact_info,
        "summary": parsed_resume.sections.summary,
        "skills": candidate_skills,
        "raw_resume_text": parsed_resume.raw_text,
        "multimodal_analysis": multimodal_summary_for_fairness,
    }
    anonymized_view = fairness_auditor.anonymize_for_review(cand_dict)

    # 8. Build Database Document
    now_iso = datetime.now(timezone.utc).isoformat()
    claim_dump = claim_result.model_dump() if claim_result is not None else None
    evaluation_record = {
        "evaluation_id": f"eval-{uuid.uuid4().hex[:8]}",
        "job_id": job_id,
        "ranking_mode": normalized_mode,
        "similarity_score": pure_semantic["similarity_score"],
        "overall_fit_score": effective_fit_score,
        "hybrid_fit_score": hybrid_score.overall_score,
        "recommendation": hybrid_score.recommendation,
        "is_advisory_only": True,
        "has_multimodal": hybrid_score.has_multimodal,
        "multimodal_opted_in": bool(has_video),
        "embedding_backend": settings.EMBEDDING_BACKEND,
        "embedding_source": semantic_result.embedding_source,
        "extraction_method": parsed_resume.extraction_method,
        "ocr_used": parsed_resume.ocr_used,
        "component_breakdown": {k: v.model_dump() for k, v in hybrid_score.components.items()},
        "skill_gap": semantic_result.skill_gap.model_dump(),
        "claim_verification": claim_dump,
        "strengths": hybrid_score.strengths,
        "areas_for_probing": hybrid_score.areas_for_probing,
        "recruiter_executive_summary": hybrid_score.recruiter_executive_summary,
        "evaluated_at": now_iso,
    }

    multimodal_doc = (
        {
            "transcript": transcript_text,
            "duration_seconds": transcription_result.duration_seconds if transcription_result else 0.0,
            "words_per_minute": prosody_result.words_per_minute if prosody_result else None,
            "speaking_pace": prosody_result.speaking_pace if prosody_result else None,
            "filler_word_ratio": prosody_result.filler_word_ratio if prosody_result else None,
            "sentiment_label": sentiment_result.label if sentiment_result else None,
            "sentiment_score": sentiment_result.polarity_score if sentiment_result else None,
            "sentiment_positive_prob": sentiment_result.positive_prob if sentiment_result else None,
            "sentiment_neutral_prob": sentiment_result.neutral_prob if sentiment_result else None,
            "sentiment_negative_prob": sentiment_result.negative_prob if sentiment_result else None,
            "presentation_score": prosody_result.overall_presentation_score if prosody_result else None,
            "vocal_energy_score": prosody_result.vocal_energy_score if prosody_result else None,
            "visual_engagement_score": prosody_result.visual_engagement_score if prosody_result else None,
            "analysis_mode": (
                prosody_result.analysis_mode
                if prosody_result
                else ("claim_verification_only" if claim_result is not None else "text_only")
            ),
        }
        if has_video and (prosody_result or sentiment_result or claim_result)
        else {"analysis_mode": "text_only"}
    )

    candidate_doc = {
        "candidate_id": candidate_id,
        "contact_info": contact_info,
        "summary": parsed_resume.sections.summary,
        "skills": candidate_skills,
        "sections": sections_dict,
        "multimodal_analysis": multimodal_doc,
        "evaluations": [evaluation_record],
        "anonymized_view": anonymized_view.model_dump(),
        "status": "screened",
        "created_at": now_iso,
        "updated_at": now_iso,
    }

    candidates_col = get_collection(COLLECTION_CANDIDATES)
    await candidates_col.insert_one(candidate_doc)

    eval_col = get_collection(COLLECTION_EVALUATIONS)
    await eval_col.insert_one({
        "candidate_id": candidate_id,
        **evaluation_record,
    })

    return {
        "candidate_id": candidate_id,
        "candidate_name": candidate_name,
        "job_id": job_id,
        "ranking_mode": normalized_mode,
        "similarity_score": pure_semantic["similarity_score"],
        "overall_fit_score": effective_fit_score,
        "hybrid_fit_score": hybrid_score.overall_score,
        "recommendation": hybrid_score.recommendation,
        "is_advisory_only": True,
        "has_multimodal": hybrid_score.has_multimodal,
        "multimodal_opted_in": bool(has_video),
        "embedding_backend": settings.EMBEDDING_BACKEND,
        "embedding_source": semantic_result.embedding_source,
        "extraction_method": parsed_resume.extraction_method,
        "ocr_used": parsed_resume.ocr_used,
        "components": {k: v.model_dump() for k, v in hybrid_score.components.items()},
        "skill_gap": semantic_result.skill_gap.model_dump(),
        "claim_verification": claim_dump,
        "recruiter_executive_summary": hybrid_score.recruiter_executive_summary,
        "anonymized_view": anonymized_view.model_dump(),
    }


@router.post(
    "/re-rank/{job_id}",
    response_model=List[Dict[str, Any]],
    dependencies=[Depends(require_admin_token)],
)
async def rerank_candidates(job_id: str):
    """
    Re-scores all candidates previously evaluated for a specific Job Description
    using updated section and modality weights, updating the persisted leaderboard.
    """
    jobs_col = get_collection(COLLECTION_JOBS)
    job_doc = await jobs_col.find_one({"job_id": job_id})
    if not job_doc:
        raise HTTPException(status_code=404, detail=f"Job Profile '{job_id}' not found")

    weights = job_doc.get("scoring_weights", {})
    candidates_col = get_collection(COLLECTION_CANDIDATES)

    cursor = candidates_col.find({"evaluations.job_id": job_id})
    candidates_list = await cursor.to_list()

    reranked_results = []
    now_iso = datetime.now(timezone.utc).isoformat()

    for cand in candidates_list:
        candidate_id = cand.get("candidate_id")
        candidate_name = cand.get("contact_info", {}).get("name", "Candidate")

        sections = cand.get("sections", {})
        skills = cand.get("skills", [])
        raw_resume = sections.get("raw_text", "") or " ".join(
            str(v) for v in sections.values() if isinstance(v, str)
        )
        multimodal = cand.get("multimodal_analysis") or {}
        has_multimodal = bool(multimodal and multimodal.get("analysis_mode") != "text_only")

        pure_sem = semantic_matcher.evaluate_pure_semantic(
            resume_text=raw_resume,
            jd_data=job_doc,
        )
        semantic_res = semantic_matcher.evaluate_match(
            candidate_sections=sections,
            candidate_skills=skills,
            jd_data=job_doc,
            scoring_weights=weights,
        )

        sent_obj: Optional[SentimentAnalysisResult] = None
        pros_obj: Optional[ProsodyVisionResult] = None
        claim_obj: Optional[ClaimVerificationResult] = None

        if has_multimodal:
            if multimodal.get("sentiment_score") is not None:
                sent_obj = SentimentAnalysisResult(
                    label=multimodal.get("sentiment_label", "NEUTRAL"),
                    polarity_score=float(multimodal["sentiment_score"]),
                    positive_prob=multimodal.get("sentiment_positive_prob"),
                    neutral_prob=multimodal.get("sentiment_neutral_prob"),
                    negative_prob=multimodal.get("sentiment_negative_prob"),
                )
            if multimodal.get("presentation_score") is not None:
                pros_obj = ProsodyVisionResult(
                    speaking_pace=multimodal.get("speaking_pace", "optimal"),
                    words_per_minute=float(multimodal.get("words_per_minute", 135.0)),
                    filler_word_ratio=float(multimodal.get("filler_word_ratio", 0.0)),
                    overall_presentation_score=float(multimodal.get("presentation_score", 85.0)),
                )
            existing_claims = None
            for ev in cand.get("evaluations", []):
                if ev.get("job_id") == job_id:
                    existing_claims = ev.get("claim_verification")
                    break
            if existing_claims:
                claim_obj = ClaimVerificationResult(
                    credibility_score=float(existing_claims.get("credibility_score", 80.0)),
                    aligned=existing_claims.get("aligned", []),
                    mentioned_only_in_video=existing_claims.get("mentioned_only_in_video", []),
                    mentioned_only_in_resume=existing_claims.get("mentioned_only_in_resume", []),
                    potential_discrepancy=existing_claims.get("potential_discrepancy", []),
                )

        new_hybrid = hybrid_scorer.score_candidate(
            candidate_name=candidate_name,
            job_title=job_doc.get("title", "Target Role"),
            semantic_match=semantic_res,
            sentiment=sent_obj,
            prosody=pros_obj,
            claim_verification=claim_obj,
            custom_weights=weights,
        )

        evaluations = cand.get("evaluations", [])
        for ev in evaluations:
            if ev.get("job_id") == job_id:
                ev["similarity_score"] = pure_sem["similarity_score"]
                ev["hybrid_fit_score"] = new_hybrid.overall_score
                ev["overall_fit_score"] = (
                    pure_sem["overall_fit_score"]
                    if ev.get("ranking_mode") == "base"
                    else new_hybrid.overall_score
                )
                ev["recommendation"] = new_hybrid.recommendation
                ev["has_multimodal"] = new_hybrid.has_multimodal
                ev["embedding_backend"] = settings.EMBEDDING_BACKEND
                ev["embedding_source"] = semantic_res.embedding_source
                ev["component_breakdown"] = {
                    k: v.model_dump() for k, v in new_hybrid.components.items()
                }
                ev["strengths"] = new_hybrid.strengths
                ev["areas_for_probing"] = new_hybrid.areas_for_probing
                ev["recruiter_executive_summary"] = new_hybrid.recruiter_executive_summary
                ev["updated_at"] = now_iso

        await candidates_col.update_one(
            {"candidate_id": candidate_id},
            {"$set": {"evaluations": evaluations, "updated_at": now_iso}},
        )

        reranked_results.append({
            "candidate_id": candidate_id,
            "candidate_name": candidate_name,
            "similarity_score": pure_sem["similarity_score"],
            "overall_fit_score": new_hybrid.overall_score,
            "recommendation": new_hybrid.recommendation,
            "has_multimodal": new_hybrid.has_multimodal,
            "embedding_backend": settings.EMBEDDING_BACKEND,
            "embedding_source": semantic_res.embedding_source,
            "skill_coverage_pct": semantic_res.skill_gap.coverage_pct,
            "recruiter_executive_summary": new_hybrid.recruiter_executive_summary,
        })

    reranked_results.sort(key=lambda x: x["overall_fit_score"], reverse=True)
    return reranked_results
