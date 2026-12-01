import logging
from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field
from backend.app.models.job_profile import UNIFIED_DEFAULT_WEIGHTS
from backend.app.services.nlp.matcher import MatchEvaluationResult
from backend.app.services.multimodal.sentiment_analyzer import SentimentAnalysisResult
from backend.app.services.multimodal.prosody_vision import ProsodyVisionResult
from backend.app.services.multimodal.claim_verifier import ClaimVerificationResult

logger = logging.getLogger("app.services.ranking.hybrid_scorer")

DEFAULT_WEIGHTS: Dict[str, float] = dict(UNIFIED_DEFAULT_WEIGHTS)


class ScoreComponent(BaseModel):
    name: str
    raw_score: float = Field(..., ge=0.0, le=100.0)
    weight: float = Field(..., ge=0.0, le=1.0)
    weighted_score: float = Field(..., ge=0.0, le=100.0)
    status: str = Field(..., description="Excellent, Strong, Moderate, Needs Review")
    details: str


class HybridScoreResult(BaseModel):
    overall_score: float = Field(..., ge=0.0, le=100.0)
    recommendation: str = Field(
        ...,
        description="Strong Hire, Hire, Further Review, Hold / Revisit, Consider Alternate Role",
    )
    is_advisory_only: bool = Field(default=True, description="Strict compliance: Never auto-rejects")
    has_multimodal: bool = Field(default=False, description="True when video/speech telemetry is scored")
    components: Dict[str, ScoreComponent]
    strengths: List[str] = Field(default_factory=list)
    areas_for_probing: List[str] = Field(default_factory=list)
    recruiter_executive_summary: str


class HybridScorerService:
    """
    Ranks candidates by synthesizing unified text-semantic scores and optional multimodal
    speech/video/claim signals. Drops multimodal components and renormalizes weights when
    no video interview is provided so weights always sum to 1.0 over active components.
    """

    def score_candidate(
        self,
        candidate_name: str,
        job_title: str,
        semantic_match: MatchEvaluationResult,
        sentiment: Optional[SentimentAnalysisResult] = None,
        prosody: Optional[ProsodyVisionResult] = None,
        claim_verification: Optional[ClaimVerificationResult] = None,
        custom_weights: Optional[Dict[str, float]] = None,
    ) -> HybridScoreResult:
        """
        Synthesizes active screening components into an explainable composite scorecard.
        When sentiment/prosody/claim_verification are None (text-only candidates), those
        components are omitted and remaining text weights are renormalized to sum to 1.0.
        """
        weights = dict(DEFAULT_WEIGHTS)
        if custom_weights:
            for k, v in custom_weights.items():
                if k in weights and v is not None:
                    weights[k] = max(0.0, float(v))

        # 1. Active text/semantic component specs: (key, display_name, raw_score, details)
        skill_score = semantic_match.section_scores.get("skills", 0.0)
        exp_score = semantic_match.section_scores.get("experience", 0.0)
        edu_score = semantic_match.section_scores.get("education", 0.0)
        sem_score = semantic_match.section_scores.get("semantic_fit", 0.0)

        active_specs: List[Tuple[str, str, float, str]] = [
            (
                "skill_match",
                "Skill Coverage & Overlap",
                skill_score,
                f"{semantic_match.skill_gap.coverage_pct}% required skill coverage ({len(semantic_match.skill_gap.matched_skills)} matched).",
            ),
            (
                "experience_match",
                "Career Experience & Semantics",
                exp_score,
                f"Semantic experience fit score: {exp_score:.1f}/100.",
            ),
            (
                "education_match",
                "Education & Qualifications",
                edu_score,
                f"Academic alignment score: {edu_score:.1f}/100.",
            ),
            (
                "semantic_fit",
                "Holistic Semantic Fit",
                sem_score,
                f"Overall resume-JD semantic similarity: {sem_score:.1f}/100.",
            ),
        ]

        if prosody is not None:
            active_specs.append((
                "multimodal_presentation",
                "Speech Delivery & Visual Engagement",
                prosody.overall_presentation_score,
                f"Pace: {prosody.speaking_pace} ({prosody.words_per_minute:.0f} WPM), filler ratio: {prosody.filler_word_ratio*100:.1f}%.",
            ))

        if sentiment is not None:
            sent_score = sentiment.polarity_score * 100.0
            active_specs.append((
                "sentiment_engagement",
                "Interview Sentiment & Tone",
                sent_score,
                f"Tone: {sentiment.label} ({sentiment.polarity_score:.2f} polarity).",
            ))

        if claim_verification is not None:
            active_specs.append((
                "claim_credibility",
                "Cross-Modal Claim Consistency",
                claim_verification.credibility_score,
                f"{len(claim_verification.aligned)} aligned claims, {len(claim_verification.potential_discrepancy)} flagged discrepancies.",
            ))

        # 2. Renormalize ONLY over components actually used
        active_keys = [spec[0] for spec in active_specs]
        total_active_w = sum(weights.get(k, 0.0) for k in active_keys)
        if total_active_w <= 0.0:
            norm_weights = {k: 1.0 / len(active_keys) for k in active_keys}
        else:
            norm_weights = {k: weights.get(k, 0.0) / total_active_w for k in active_keys}

        components: Dict[str, ScoreComponent] = {}
        overall_raw = 0.0
        for key, display_name, raw_val, details in active_specs:
            w = norm_weights[key]
            weighted = raw_val * w
            overall_raw += weighted
            components[key] = ScoreComponent(
                name=display_name,
                raw_score=round(raw_val, 1),
                weight=round(w, 6),
                weighted_score=round(weighted, 2),
                status=self._get_status(raw_val),
                details=details,
            )

        overall = max(0.0, min(100.0, round(overall_raw, 1)))

        if overall >= 88.0:
            recommendation = "Strong Hire"
        elif overall >= 75.0:
            recommendation = "Hire"
        elif overall >= 62.0:
            recommendation = "Further Review"
        elif overall >= 50.0:
            recommendation = "Hold / Revisit"
        else:
            recommendation = "Consider Alternate Role"

        has_multimodal = any(x is not None for x in (sentiment, prosody, claim_verification))
        strengths, probing = self._generate_explainability(
            semantic_match, sentiment, prosody, claim_verification
        )

        if has_multimodal and prosody is not None and claim_verification is not None:
            exec_summary = (
                f"{candidate_name} evaluated for '{job_title}' with composite fit score of {overall:.1f}/100 "
                f"({recommendation}). Demonstrates {semantic_match.skill_gap.coverage_pct:.0f}% skill coverage with "
                f"{prosody.speaking_pace} verbal articulation and {claim_verification.credibility_score:.0f}/100 claim credibility."
            )
        else:
            exec_summary = (
                f"{candidate_name} evaluated for '{job_title}' (text-only resume screening) with composite fit score "
                f"of {overall:.1f}/100 ({recommendation}). Demonstrates {semantic_match.skill_gap.coverage_pct:.0f}% required skill coverage."
            )

        return HybridScoreResult(
            overall_score=overall,
            recommendation=recommendation,
            is_advisory_only=True,
            has_multimodal=has_multimodal,
            components=components,
            strengths=strengths,
            areas_for_probing=probing,
            recruiter_executive_summary=exec_summary,
        )

    def _get_status(self, score: float) -> str:
        if score >= 88.0:
            return "Excellent"
        elif score >= 75.0:
            return "Strong"
        elif score >= 60.0:
            return "Moderate"
        else:
            return "Needs Review"

    def _generate_explainability(
        self,
        semantic_match: MatchEvaluationResult,
        sentiment: Optional[SentimentAnalysisResult],
        prosody: Optional[ProsodyVisionResult],
        claim_verification: Optional[ClaimVerificationResult],
    ) -> Tuple[List[str], List[str]]:
        """Generates actionable bullet points for recruiter interview preparation."""
        strengths = []
        probing = []

        if semantic_match.skill_gap.coverage_pct >= 75.0:
            strengths.append(
                f"High core skill coverage ({semantic_match.skill_gap.coverage_pct:.0f}%) matching key requirements."
            )
        if semantic_match.skill_gap.missing_required_skills:
            missing_str = ", ".join(semantic_match.skill_gap.missing_required_skills[:3])
            probing.append(f"Probe hands-on proficiency in missing required skills: {missing_str}.")

        if prosody is not None:
            if prosody.speaking_pace == "optimal" and prosody.filler_word_ratio < 0.03:
                strengths.append(
                    f"Articulate verbal presentation with optimal cadence ({prosody.words_per_minute:.0f} WPM) and minimal filler words."
                )
            elif prosody.filler_word_ratio > 0.05:
                probing.append(
                    f"Noticeable verbal hesitation ({prosody.filler_word_ratio*100:.1f}% filler words). Test candidate under live technical questioning."
                )

        if sentiment is not None and sentiment.label == "POSITIVE":
            strengths.append(
                f"Strong professional enthusiasm and constructive problem-solving tone ({sentiment.polarity_score:.2f} polarity)."
            )

        if claim_verification is not None:
            if claim_verification.potential_discrepancy:
                for disc in claim_verification.potential_discrepancy:
                    probing.append(f"Investigate timeline/role assertion: {disc.explanation}")
            elif len(claim_verification.aligned) >= 3:
                strengths.append(
                    f"High cross-modal consistency ({len(claim_verification.aligned)} competencies independently verified in both speech and resume)."
                )

        return strengths[:4], probing[:4]


hybrid_scorer = HybridScorerService()
