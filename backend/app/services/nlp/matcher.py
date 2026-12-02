import hashlib
import logging
import math
import numpy as np
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field
from backend.app.core.config import settings
from backend.app.models.job_profile import TEXT_WEIGHT_KEYS, UNIFIED_DEFAULT_WEIGHTS
from backend.app.services.nlp.preprocessor import nlp_preprocessor
from backend.app.services.nlp.skill_extractor import skill_extractor

logger = logging.getLogger("app.services.nlp.matcher")


class SkillGapReport(BaseModel):
    matched_skills: List[str]
    missing_required_skills: List[str]
    missing_preferred_skills: List[str]
    coverage_pct: float = Field(..., ge=0.0, le=100.0)
    recommendations: List[str] = Field(default_factory=list)


class MatchEvaluationResult(BaseModel):
    overall_fit_score: float = Field(..., ge=0.0, le=100.0)
    section_scores: Dict[str, float] = Field(
        ...,
        description="Individual section similarities: skills, experience, education, semantic_fit",
    )
    skill_gap: SkillGapReport
    embedding_source: str = Field(
        default="hash_fallback",
        description="bert_base_uncased, sentence_transformers, fastembed_onnx, multiview_finetuned, or hash_fallback",
    )
    fit_summary: str


CATEGORY_RECOMMENDATION_TEMPLATES = {
    "frameworks": "Build and showcase a hands-on project integrating {skills} (e.g. end-to-end API or dashboard).",
    "languages": "Complete core coding assessments or open-source PRs demonstrating proficiency in {skills}.",
    "databases": "Implement production data modeling and query optimization workflows with {skills}.",
    "cloud_devops": "Deploy containerized CI/CD microservices with automated deployment scripts using {skills}.",
    "ai_ml": "Fine-tune and evaluate transformer or multimodal pipelines utilizing {skills} on benchmark datasets.",
}


class SemanticEmbeddingEngine:
    """
    Configurable dense semantic encoder supporting:
    - EMBEDDING_BACKEND=bert -> BertEncoder (bert-base-uncased, 768-d mean pooled)
    - EMBEDDING_BACKEND=minilm -> SentenceTransformer (all-MiniLM-L6-v2, 384-d)
    - EMBEDDING_BACKEND=fastembed -> ONNX MiniLM via FastEmbed (384-d, no PyTorch)
    - EMBEDDING_BACKEND=finetuned -> Multiview checkpoint (falls back to bert if missing)
    Falls back cleanly to deterministic n-gram feature hashing (hash_fallback) with WARNING logs.
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        backend: Optional[str] = None,
        allow_fallback: Optional[bool] = None,
    ):
        self.backend = (backend or settings.EMBEDDING_BACKEND or "bert").strip().lower()
        self.model_name = model_name or settings.EMBEDDING_MODEL_NAME
        self.allow_fallback = (
            settings.ALLOW_EMBEDDING_FALLBACK if allow_fallback is None else bool(allow_fallback)
        )
        self.dim = 768 if self.backend in {"bert", "finetuned"} else 384
        self.model = None
        self.fastembed_model = None
        self.bert_encoder = None
        self.multiview_service = None
        self.is_fallback = True
        self.embedding_source = "hash_fallback"
        self._load_model()

    def _load_model(self):
        if self.backend == "finetuned":
            try:
                from backend.app.services.nlp.multiview import MultiviewEmbeddingService

                self.multiview_service = MultiviewEmbeddingService(
                    settings.MULTIVIEW_CHECKPOINT_PATH
                )
                self.dim = self.multiview_service.dim
                self.is_fallback = False
                self.embedding_source = "multiview_finetuned"
                return
            except Exception as exc:
                logger.warning(
                    f"Finetuned multiview checkpoint unavailable ({exc}); "
                    "falling back to zero-shot bert-base-uncased."
                )
                self.multiview_service = None
                self._try_load_bert()
                return

        if self.backend == "bert":
            self._try_load_bert()
            return

        if self.backend == "fastembed":
            self._try_load_fastembed()
            return

        if self.backend == "minilm":
            try:
                from sentence_transformers import SentenceTransformer

                self.model = SentenceTransformer(self.model_name)
                self.dim = 384
                self.is_fallback = False
                self.embedding_source = "sentence_transformers"
                logger.info(f"Loaded sentence-transformers model: {self.model_name}")
                return
            except Exception as e:
                if not self.allow_fallback:
                    raise RuntimeError(
                        f"Semantic model '{self.model_name}' unavailable ({e}) and "
                        "ALLOW_EMBEDDING_FALLBACK=False; refusing silent hash fallback."
                    ) from e
                logger.warning(
                    f"Semantic model '{self.model_name}' unavailable ({e}). "
                    "Falling back to deterministic 384-d n-gram hash projection (hash_fallback)."
                )
        else:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"Unknown EMBEDDING_BACKEND '{self.backend}' and ALLOW_EMBEDDING_FALLBACK=False."
                )
            logger.warning(
                f"Unknown EMBEDDING_BACKEND '{self.backend}'; using hash_fallback."
            )

        self._activate_hash_fallback()

    def _activate_hash_fallback(self) -> None:
        """Release optional encoders and expose the deterministic fallback state."""
        self.model = None
        self.fastembed_model = None
        self.bert_encoder = None
        self.multiview_service = None
        self.dim = 384
        self.is_fallback = True
        self.embedding_source = "hash_fallback"

    def _try_load_fastembed(self) -> None:
        """Load the Torch-free ONNX MiniLM encoder used by constrained deployments."""
        try:
            from fastembed import TextEmbedding

            self.fastembed_model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=settings.FASTEMBED_CACHE_DIR,
                threads=settings.FASTEMBED_THREADS,
            )
            self.dim = int(getattr(self.fastembed_model, "embedding_size", 384) or 384)
            self.is_fallback = False
            self.embedding_source = "fastembed_onnx"
            logger.info("Loaded FastEmbed ONNX model: %s", self.model_name)
        except Exception as exc:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"FastEmbed model '{self.model_name}' unavailable ({exc}) and "
                    "ALLOW_EMBEDDING_FALLBACK=False; refusing silent hash fallback."
                ) from exc
            logger.warning(
                "FastEmbed model '%s' unavailable (%s). Falling back to deterministic "
                "384-d n-gram hash projection (hash_fallback).",
                self.model_name,
                exc,
            )
            self._activate_hash_fallback()

    def _try_load_bert(self):
        try:
            from backend.app.services.nlp.bert_encoder import BertEncoder

            self.bert_encoder = BertEncoder(model_name="bert-base-uncased")
            self.dim = self.bert_encoder.dim
            self.is_fallback = False
            self.embedding_source = "bert_base_uncased"
        except Exception as e:
            if not self.allow_fallback:
                raise RuntimeError(
                    f"Requested BERT encoder ('bert-base-uncased') unavailable ({e}) and "
                    "ALLOW_EMBEDDING_FALLBACK=False; refusing silent hash fallback."
                ) from e
            logger.warning(
                f"BertEncoder unavailable ({e}). "
                "Falling back to deterministic 384-d n-gram hash projection (hash_fallback)."
            )
            self._activate_hash_fallback()

    def embed_text_with_source(self, text: str) -> tuple[np.ndarray, str]:
        """Returns normalized dense vector alongside actual embedding source."""
        if not text or not text.strip():
            return np.zeros(self.dim, dtype=np.float32), self.embedding_source

        if self.multiview_service is not None:
            try:
                emb = self.multiview_service.encode_text(text)
                return emb.astype(np.float32), self.embedding_source
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(f"Multiview encoding failed ({exc}).") from exc
                logger.warning(f"Multiview encoding failed ({exc}); using hash_fallback.")

        if self.bert_encoder is not None:
            try:
                emb = self.bert_encoder.encode(text)
                return emb.astype(np.float32), self.embedding_source
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(f"BertEncoder encoding failed ({exc}).") from exc
                logger.warning(f"BertEncoder encoding failed ({exc}); using hash_fallback.")

        if self.model is not None:
            try:
                emb = self.model.encode(text, convert_to_numpy=True, normalize_embeddings=True)
                return emb.astype(np.float32), "sentence_transformers"
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(f"SentenceTransformer encoding failed ({exc}).") from exc
                logger.warning(
                    f"SentenceTransformer encoding failed ({exc}); falling back to hash_fallback."
                )

        if self.fastembed_model is not None:
            try:
                embedding = np.asarray(
                    next(iter(self.fastembed_model.embed([text]))), dtype=np.float32
                ).reshape(-1)
                if embedding.shape != (self.dim,):
                    raise ValueError(
                        f"FastEmbed returned {embedding.shape[0]} dimensions; expected {self.dim}."
                    )
                norm = float(np.linalg.norm(embedding))
                if not np.isfinite(norm) or norm == 0.0:
                    raise ValueError("FastEmbed returned a non-finite or zero vector.")
                return (embedding / norm).astype(np.float32), "fastembed_onnx"
            except Exception as exc:
                if not self.allow_fallback:
                    raise RuntimeError(f"FastEmbed encoding failed ({exc}).") from exc
                logger.warning("FastEmbed encoding failed (%s); falling back to hash_fallback.", exc)
                self._activate_hash_fallback()

        if not self.allow_fallback:
            raise RuntimeError("No semantic encoder loaded and ALLOW_EMBEDDING_FALLBACK=False.")
        return self._deterministic_hash_embedding(text), "hash_fallback"

    def embed_text(self, text: str) -> np.ndarray:
        """Returns L2-normalized dense numpy vector."""
        vec, _ = self.embed_text_with_source(text)
        return vec

    def _deterministic_hash_embedding(self, text: str) -> np.ndarray:
        """
        Creates a reproducible, L2-normalized dense vector using
        sub-word and bigram feature hashing (not TF-IDF).
        """
        words = text.lower().split()
        if not words:
            return np.zeros(self.dim, dtype=np.float32)

        vec = np.zeros(self.dim, dtype=np.float32)
        total_tokens = len(words)

        for idx, word in enumerate(words):
            weight = 1.0 / (1.0 + math.log1p(idx / total_tokens))
            h1 = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            h2 = int(hashlib.sha256(word.encode("utf-8")).hexdigest(), 16)

            bucket1 = h1 % self.dim
            bucket2 = h2 % self.dim
            sign1 = 1.0 if (h1 & 1) else -1.0
            sign2 = 1.0 if (h2 & 1) else -1.0

            vec[bucket1] += sign1 * weight
            vec[bucket2] += sign2 * weight * 0.5

            if idx > 0:
                bigram = f"{words[idx-1]}_{word}"
                hb = int(hashlib.md5(bigram.encode("utf-8")).hexdigest(), 16)
                bucket_b = hb % self.dim
                sign_b = 1.0 if (hb & 1) else -1.0
                vec[bucket_b] += sign_b * weight * 1.5

        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    def cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Calculates true cosine similarity clipped to [0.0, 1.0]."""
        n1 = float(np.linalg.norm(v1))
        n2 = float(np.linalg.norm(v2))
        if n1 == 0.0 or n2 == 0.0:
            return 0.0
        cos = float(np.dot(v1, v2) / (n1 * n2))
        return round(max(0.0, min(1.0, cos)), 4)


class SemanticMatcherService:
    """
    Computes NLTK-preprocessed semantic similarity between candidate resumes and job
    descriptions across both section-weighted matching and pure-BERT 0-1 cosine mode.
    """

    def __init__(self):
        self.embedding_engine = SemanticEmbeddingEngine()

    def evaluate_pure_semantic(
        self,
        resume_text: str,
        jd_data: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Abstract-compliant pure semantic ranking mode:
        NLTK preprocesses resume & JD text -> embeds both -> returns cosine similarity in [0, 1].
        """
        clean_resume = nlp_preprocessor.preprocess_for_matching(resume_text)
        jd_parts = [
            jd_data.get("title", ""),
            jd_data.get("description", ""),
            " ".join(jd_data.get("required_skills", [])),
            " ".join(jd_data.get("preferred_skills", [])),
            " ".join(jd_data.get("responsibilities", [])),
            jd_data.get("education_level", ""),
        ]
        clean_jd = nlp_preprocessor.preprocess_for_matching(" ".join(p for p in jd_parts if p))

        if self.embedding_engine.multiview_service is not None:
            try:
                emb_res = self.embedding_engine.multiview_service.encode_resume(resume_text)
                emb_jd = self.embedding_engine.multiview_service.encode_jd(jd_data)
                similarity = self.embedding_engine.cosine_similarity(emb_res, emb_jd)
                return {
                    "similarity_score": similarity,
                    "overall_fit_score": round(similarity * 100.0, 1),
                    "embedding_source": self.embedding_engine.embedding_source,
                    "preprocessed_resume_tokens": len(clean_resume.split()),
                }
            except Exception as exc:
                logger.warning(f"Multiview pure semantic failed ({exc}); falling back to text vector.")

        emb_res, src_res = self.embedding_engine.embed_text_with_source(clean_resume)
        emb_jd, src_jd = self.embedding_engine.embed_text_with_source(clean_jd)
        similarity = self.embedding_engine.cosine_similarity(emb_res, emb_jd)
        source = "hash_fallback" if "hash_fallback" in {src_res, src_jd} else src_res

        return {
            "similarity_score": similarity,
            "overall_fit_score": round(similarity * 100.0, 1),
            "embedding_source": source,
            "preprocessed_resume_tokens": len(clean_resume.split()),
        }

    def evaluate_match(
        self,
        candidate_sections: Dict[str, str],
        candidate_skills: List[str],
        jd_data: Dict[str, Any],
        scoring_weights: Optional[Dict[str, float]] = None,
    ) -> MatchEvaluationResult:
        """
        Evaluates candidate against JD with NLTK preprocessing, unified section weights,
        and skill-gap analysis.
        """
        raw_weights = scoring_weights or jd_data.get("scoring_weights") or {}
        text_weights = {
            k: max(0.0, float(raw_weights.get(k, UNIFIED_DEFAULT_WEIGHTS[k])))
            for k in TEXT_WEIGHT_KEYS
        }
        total_w = sum(text_weights.values())
        if total_w <= 0.0:
            w_skills = w_exp = w_edu = w_sem = 0.25
        else:
            w_skills = text_weights["skill_match"] / total_w
            w_exp = text_weights["experience_match"] / total_w
            w_edu = text_weights["education_match"] / total_w
            w_sem = text_weights["semantic_fit"] / total_w

        required_skills = jd_data.get("required_skills", [])
        preferred_skills = jd_data.get("preferred_skills", [])

        # 1. Skill Gap Analysis & Overlap Score
        skill_report = skill_extractor.match_skills(
            candidate_skills=candidate_skills,
            required_skills=required_skills,
            preferred_skills=preferred_skills,
        )
        skills_score = skill_report.overall_skill_score

        # 2. Experience Section Semantic Similarity (NLTK-preprocessed)
        raw_cand_exp = candidate_sections.get("experience_projects", "") or candidate_sections.get(
            "raw_text", ""
        )
        cand_exp_text = nlp_preprocessor.preprocess_for_matching(raw_cand_exp)
        jd_responsibilities = " ".join(jd_data.get("responsibilities", []))
        jd_desc = jd_data.get("description", "")
        jd_exp_target = nlp_preprocessor.preprocess_for_matching(f"{jd_desc} {jd_responsibilities}")

        exp_emb_cand, src_exp = self.embedding_engine.embed_text_with_source(cand_exp_text)
        exp_emb_jd, _ = self.embedding_engine.embed_text_with_source(jd_exp_target)
        exp_similarity = self.embedding_engine.cosine_similarity(exp_emb_cand, exp_emb_jd)
        exp_score = round(exp_similarity * 100.0, 1)

        # 3. Education Section Semantic Similarity (NLTK-preprocessed)
        cand_edu_text = nlp_preprocessor.preprocess_for_matching(
            candidate_sections.get("education", "")
        )
        jd_edu_target = nlp_preprocessor.preprocess_for_matching(
            f"{jd_data.get('education_level', '')} {jd_data.get('title', '')}"
        )
        edu_emb_cand, src_edu = self.embedding_engine.embed_text_with_source(cand_edu_text)
        edu_emb_jd, _ = self.embedding_engine.embed_text_with_source(jd_edu_target)
        edu_similarity = self.embedding_engine.cosine_similarity(edu_emb_cand, edu_emb_jd)
        edu_score = round(edu_similarity * 100.0, 1)

        # 4. Overall Holistic Semantic Fit (NLTK-preprocessed or structured Multiview)
        raw_cand_full = candidate_sections.get("raw_text", "") or " ".join(
            str(v) for v in candidate_sections.values() if isinstance(v, str)
        )
        if self.embedding_engine.multiview_service is not None:
            try:
                full_emb_cand = self.embedding_engine.multiview_service.encode_resume(raw_cand_full)
                full_emb_jd = self.embedding_engine.multiview_service.encode_jd(jd_data)
                src_full = self.embedding_engine.embedding_source
                sem_similarity = self.embedding_engine.cosine_similarity(full_emb_cand, full_emb_jd)
            except Exception as exc:
                logger.warning(f"Multiview holistic fit failed ({exc}); using flat encoder.")
                cand_full_text = nlp_preprocessor.preprocess_for_matching(raw_cand_full)
                jd_full_target = nlp_preprocessor.preprocess_for_matching(
                    f"{jd_desc} {' '.join(required_skills)}"
                )
                full_emb_cand, src_full = self.embedding_engine.embed_text_with_source(cand_full_text)
                full_emb_jd, _ = self.embedding_engine.embed_text_with_source(jd_full_target)
                sem_similarity = self.embedding_engine.cosine_similarity(full_emb_cand, full_emb_jd)
        else:
            cand_full_text = nlp_preprocessor.preprocess_for_matching(raw_cand_full)
            jd_full_target = nlp_preprocessor.preprocess_for_matching(
                f"{jd_desc} {' '.join(required_skills)}"
            )
            full_emb_cand, src_full = self.embedding_engine.embed_text_with_source(cand_full_text)
            full_emb_jd, _ = self.embedding_engine.embed_text_with_source(jd_full_target)
            sem_similarity = self.embedding_engine.cosine_similarity(full_emb_cand, full_emb_jd)
        sem_score = round(sem_similarity * 100.0, 1)

        overall_fit = (
            (skills_score * w_skills)
            + (exp_score * w_exp)
            + (edu_score * w_edu)
            + (sem_score * w_sem)
        )
        overall_fit = max(0.0, min(100.0, round(overall_fit, 1)))

        recommendations = self._generate_recommendations(
            skill_report.missing_required, skill_report.missing_preferred
        )

        coverage_pct = round(skill_report.required_match_ratio * 100.0, 1)
        sources = {src_exp, src_edu, src_full}
        source = "hash_fallback" if "hash_fallback" in sources else src_exp

        fit_summary = (
            f"Candidate achieved a {overall_fit}% overall match for '{jd_data.get('title', 'Target Role')}'. "
            f"Skill coverage is {coverage_pct}% ({len(skill_report.matched_required)}/{len(required_skills)} required skills matched)."
        )

        return MatchEvaluationResult(
            overall_fit_score=overall_fit,
            section_scores={
                "skills": skills_score,
                "experience": exp_score,
                "education": edu_score,
                "semantic_fit": sem_score,
            },
            skill_gap=SkillGapReport(
                matched_skills=skill_report.matched_required + skill_report.matched_preferred,
                missing_required_skills=skill_report.missing_required,
                missing_preferred_skills=skill_report.missing_preferred,
                coverage_pct=coverage_pct,
                recommendations=recommendations,
            ),
            embedding_source=source,
            fit_summary=fit_summary,
        )

    def _generate_recommendations(
        self, missing_required: List[str], missing_preferred: List[str]
    ) -> List[str]:
        """Generates actionable project or learning advice to bridge detected skill gaps."""
        recs = []

        if not missing_required and not missing_preferred:
            recs.append("Candidate demonstrates full technical skill coverage for this role.")
            return recs

        grouped_required: Dict[str, List[str]] = {}
        for skill in missing_required:
            cat = skill_extractor.category_map.get(skill, "frameworks")
            grouped_required.setdefault(cat, []).append(skill)

        for cat, skills in grouped_required.items():
            skills_str = ", ".join(skills)
            template = CATEGORY_RECOMMENDATION_TEMPLATES.get(
                cat, "Gain practical experience with {skills} through open-source code contributions."
            )
            recs.append(template.format(skills=skills_str))

        if missing_preferred:
            pref_str = ", ".join(missing_preferred[:4])
            recs.append(
                f"Bonus differentiator: Familiarize with preferred tooling ({pref_str}) to strengthen competitive positioning."
            )

        return recs


semantic_matcher = SemanticMatcherService()
