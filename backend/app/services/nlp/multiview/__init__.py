"""Multiview dual-encoder reproduction of Ceovic et al. (IEEE Access 2026)."""

from backend.app.services.nlp.multiview.augmenter import paraphrase_resume_fields
from backend.app.services.nlp.multiview.model import (
    ALL_FIELDS,
    JD_FIELDS,
    RESUME_FIELDS,
    HierarchicalFieldAggregator,
    MultiviewDualEncoder,
    MultiviewEmbeddingService,
    extract_jd_fields,
    extract_resume_fields,
    multiview_contrastive_loss,
)

__all__ = [
    "ALL_FIELDS",
    "JD_FIELDS",
    "RESUME_FIELDS",
    "HierarchicalFieldAggregator",
    "MultiviewDualEncoder",
    "MultiviewEmbeddingService",
    "extract_jd_fields",
    "extract_resume_fields",
    "multiview_contrastive_loss",
    "paraphrase_resume_fields",
]
