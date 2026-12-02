import sys
import types

import pytest
import numpy as np
from backend.app.services.nlp.matcher import (
    SemanticEmbeddingEngine,
    semantic_matcher,
    MatchEvaluationResult,
)


def test_embedding_engine_properties(caplog):
    """Verify embedding dimensions, determinism, warning on fallback, and clipped cosine [0, 1]."""
    with caplog.at_level("WARNING"):
        engine = SemanticEmbeddingEngine()
    assert engine.embedding_source == "hash_fallback"
    assert engine.is_fallback is True
    assert any("hash_fallback" in rec.message for rec in caplog.records)

    text1 = "FastAPI backend with PyTorch machine learning models"
    text2 = "FastAPI backend with PyTorch machine learning models"
    text3 = "Frontend UI design in Figma and Tailwind CSS"

    emb1 = engine.embed_text(text1)
    emb2 = engine.embed_text(text2)
    emb3 = engine.embed_text(text3)

    assert emb1.shape == (384,)
    assert emb2.shape == (384,)
    assert np.allclose(emb1, emb2, atol=1e-5)

    sim_identical = engine.cosine_similarity(emb1, emb2)
    assert 0.99 <= sim_identical <= 1.0

    sim_diff = engine.cosine_similarity(emb1, emb3)
    assert 0.0 <= sim_diff < sim_identical

    # Orthogonal and opposite vectors must clip to 0.0 (not 0.5 or negative)
    v_pos = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    v_orth = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    v_opp = np.array([-1.0, 0.0, 0.0], dtype=np.float32)
    v_zero = np.zeros(3, dtype=np.float32)

    assert engine.cosine_similarity(v_pos, v_orth) == 0.0
    assert engine.cosine_similarity(v_pos, v_opp) == 0.0
    assert engine.cosine_similarity(v_pos, v_zero) == 0.0


def test_matcher_section_weighted_evaluation():
    """Verify section-weighted similarity calculation and skill gap reporting."""
    candidate_sections = {
        "skills": "Python, FastAPI, PyTorch, Whisper, MongoDB, Docker",
        "experience_projects": "Senior AI Engineer designing multimodal speech and NLP pipelines.",
        "education": "Master of Science in Computer Science, University of Washington",
        "raw_text": "Experienced Python and PyTorch engineer deploying Whisper models on FastAPI.",
    }
    candidate_skills = ["Python", "FastAPI", "PyTorch", "Whisper", "MongoDB", "Docker"]

    jd_data = {
        "title": "Senior Multimodal AI Engineer",
        "education_level": "Master's Degree in Computer Science or related",
        "description": "Leading research and productionization of multimodal speech and NLP pipelines.",
        "responsibilities": ["Deploy Whisper models using FastAPI", "Train PyTorch neural networks"],
        "required_skills": ["Python", "FastAPI", "PyTorch", "Whisper", "Kubernetes"],
        "preferred_skills": ["Docker", "MongoDB", "ONNX Runtime"],
        "scoring_weights": {
            "skill_match": 0.40,
            "experience_match": 0.30,
            "education_match": 0.15,
            "semantic_fit": 0.15,
        },
    }

    result: MatchEvaluationResult = semantic_matcher.evaluate_match(
        candidate_sections=candidate_sections,
        candidate_skills=candidate_skills,
        jd_data=jd_data,
    )

    assert 0.0 < result.overall_fit_score <= 100.0
    assert result.embedding_source == "hash_fallback"
    assert "skills" in result.section_scores
    assert "experience" in result.section_scores

    # Skill gap report verification
    gap = result.skill_gap
    assert "Whisper" in gap.matched_skills
    assert "Python" in gap.matched_skills
    assert "Kubernetes" in gap.missing_required_skills
    assert "ONNX Runtime" in gap.missing_preferred_skills
    assert gap.coverage_pct == 80.0  # 4 out of 5 required

    # Recommendations should suggest bridging missing Kubernetes requirement
    assert len(gap.recommendations) > 0
    assert any("Kubernetes" in r for r in gap.recommendations)


def test_matcher_full_coverage_scenario():
    """Verify behavior when candidate possesses 100% of required skills."""
    candidate_sections = {
        "skills": "Python, FastAPI, Docker",
        "experience_projects": "Built REST APIs with Python and Docker.",
        "education": "BS in Computer Science",
    }
    candidate_skills = ["Python", "FastAPI", "Docker"]

    jd_data = {
        "title": "Junior Python Developer",
        "description": "Develop web services in Python and FastAPI.",
        "responsibilities": ["Maintain Dockerized endpoints"],
        "required_skills": ["Python", "FastAPI", "Docker"],
        "preferred_skills": [],
    }

    result = semantic_matcher.evaluate_match(
        candidate_sections=candidate_sections,
        candidate_skills=candidate_skills,
        jd_data=jd_data,
    )

    assert result.skill_gap.coverage_pct == 100.0
    assert len(result.skill_gap.missing_required_skills) == 0
    assert any("full technical skill coverage" in r.lower() for r in result.skill_gap.recommendations)


def test_bert_encoder_shape_and_l2_normalization(monkeypatch):
    """Verify BertEncoder mean-pooling + L2 normalization returns unit 768-d vectors."""
    import torch
    import transformers
    from backend.app.services.nlp.bert_encoder import BertEncoder

    class _FakeTokenizer:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def __call__(self, batch, **kwargs):
            bsz = len(batch)
            return {
                "input_ids": torch.ones((bsz, 4), dtype=torch.long),
                "attention_mask": torch.tensor([[1, 1, 1, 0]] * bsz, dtype=torch.long),
            }

    class _FakeOutput:
        def __init__(self, bsz):
            # Distinct token hidden states to test attention-masked mean pooling
            self.last_hidden_state = torch.arange(1, bsz * 4 * 768 + 1, dtype=torch.float32).reshape(
                bsz, 4, 768
            )

    class _FakeModel:
        config = type("Cfg", (), {"hidden_size": 768})()

        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def __call__(self, **encoded):
            bsz = encoded["input_ids"].shape[0]
            return _FakeOutput(bsz)

    monkeypatch.setattr(transformers, "AutoTokenizer", _FakeTokenizer, raising=False)
    monkeypatch.setattr(transformers, "AutoModel", _FakeModel, raising=False)

    enc = BertEncoder(model_name="bert-base-uncased", device="cpu")
    vec = enc.encode("Python BERT NLP engineer")
    assert vec.shape == (768,)
    assert np.linalg.norm(vec) == pytest.approx(1.0, abs=1e-5)

    batch_vecs = enc.encode(["Resume text A", ""])
    assert batch_vecs.shape == (2, 768)
    assert np.linalg.norm(batch_vecs[0]) == pytest.approx(1.0, abs=1e-5)
    assert np.allclose(batch_vecs[1], 0.0)


def test_pure_semantic_ranking_mode_returns_zero_to_one():
    """Verify evaluate_pure_semantic computes NLTK-preprocessed cosine similarity in [0, 1]."""
    jd = {
        "title": "NLP Engineer",
        "description": "Build BERT semantic search and Python FastAPI services.",
        "required_skills": ["Python", "BERT", "FastAPI"],
    }
    res_good = semantic_matcher.evaluate_pure_semantic(
        "Experienced Python NLP Engineer building BERT semantic search and FastAPI APIs.", jd
    )
    res_poor = semantic_matcher.evaluate_pure_semantic(
        "Pastry chef specializing in sourdough baking and culinary hospitality.", jd
    )
    assert 0.0 <= res_good["similarity_score"] <= 1.0
    assert 0.0 <= res_poor["similarity_score"] <= 1.0
    assert res_good["similarity_score"] > res_poor["similarity_score"]


def test_embedding_backend_selector_options(monkeypatch):
    """Verify EMBEDDING_BACKEND=bert|minilm|finetuned routes cleanly with offline fallback."""
    from backend.app.services.nlp.matcher import SemanticEmbeddingEngine

    for backend in ("minilm", "bert", "finetuned"):
        eng = SemanticEmbeddingEngine(backend=backend)
        assert eng.backend == backend
        assert eng.embedding_source == "hash_fallback"  # offline test mode
        vec = eng.embed_text("Python machine learning")
        assert vec.shape == (384,)


def test_fastembed_backend_uses_normalized_onnx_vectors(monkeypatch):
    """The FastEmbed path must expose a real normalized 384-d ONNX embedding."""
    from backend.app.services.nlp.matcher import SemanticEmbeddingEngine

    class _FakeTextEmbedding:
        def __init__(self, model_name, cache_dir, threads):
            assert model_name == "sentence-transformers/all-MiniLM-L6-v2"
            assert cache_dir
            assert threads == 1

        def embed(self, texts):
            assert texts == ["Python FastAPI engineer"]
            yield np.arange(1, 385, dtype=np.float32)

    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.TextEmbedding = _FakeTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)

    engine = SemanticEmbeddingEngine(backend="fastembed", allow_fallback=False)
    vector, source = engine.embed_text_with_source("Python FastAPI engineer")

    assert engine.is_fallback is False
    assert engine.embedding_source == "fastembed_onnx"
    assert source == "fastembed_onnx"
    assert vector.shape == (384,)
    assert np.linalg.norm(vector) == pytest.approx(1.0, abs=1e-5)


def test_fastembed_load_failure_uses_hash_fallback(monkeypatch, caplog):
    """FastEmbed failures retain the safe 384-d deterministic fallback when allowed."""
    from backend.app.services.nlp.matcher import SemanticEmbeddingEngine

    class _FailingTextEmbedding:
        def __init__(self, *args, **kwargs):
            raise RuntimeError("model download unavailable")

    fake_fastembed = types.ModuleType("fastembed")
    fake_fastembed.TextEmbedding = _FailingTextEmbedding
    monkeypatch.setitem(sys.modules, "fastembed", fake_fastembed)

    with caplog.at_level("WARNING"):
        engine = SemanticEmbeddingEngine(backend="fastembed", allow_fallback=True)

    assert engine.is_fallback is True
    assert engine.embedding_source == "hash_fallback"
    assert engine.embed_text("Python FastAPI engineer").shape == (384,)
    assert any("FastEmbed model" in record.message for record in caplog.records)


def test_finetuned_missing_checkpoint_logs_warning(monkeypatch, caplog):
    """EMBEDDING_BACKEND=finetuned must log warning and fall back when checkpoint missing."""
    from backend.app.core.config import settings
    from backend.app.services.nlp.matcher import SemanticEmbeddingEngine

    monkeypatch.setattr(settings, "MULTIVIEW_CHECKPOINT_PATH", "./models/multiview/does_not_exist.pt")
    with caplog.at_level("WARNING"):
        eng = SemanticEmbeddingEngine(backend="finetuned")
    assert eng.embedding_source == "hash_fallback"
    assert any("checkpoint unavailable" in r.message.lower() for r in caplog.records)


def test_strict_bert_mode_refuses_silent_hash_fallback():
    """When allow_fallback=False and BERT cannot load offline, raise RuntimeError explicitly."""
    from backend.app.services.nlp.matcher import SemanticEmbeddingEngine

    with pytest.raises(RuntimeError, match="refusing silent hash fallback"):
        SemanticEmbeddingEngine(backend="bert", allow_fallback=False)


def test_multiview_augmenter_and_loss_backward_step():
    """Verify offline paraphrase augmentation, aggregator forward, and InfoNCE+align backward step."""
    import torch
    from backend.app.services.nlp.multiview import (
        ALL_FIELDS,
        JD_FIELDS,
        RESUME_FIELDS,
        HierarchicalFieldAggregator,
        extract_jd_fields,
        extract_resume_fields,
        multiview_contrastive_loss,
        paraphrase_resume_fields,
    )

    res_txt = (
        "SUMMARY\nSenior Python and PyTorch NLP Engineer.\n"
        "TECHNICAL SKILLS\nPython, PyTorch, FastAPI, Kubernetes, Docker\n"
        "WORK EXPERIENCE\nDesigned distributed microservices with FastAPI.\n"
        "EDUCATION\nMS in Computer Science\n"
    )
    fields = extract_resume_fields(res_txt)
    assert set(fields.keys()) == set(RESUME_FIELDS)
    para = paraphrase_resume_fields(fields, seed=42, use_llm=False)
    assert set(para.keys()) == set(RESUME_FIELDS)
    assert any(para[k] != fields[k] for k in RESUME_FIELDS if fields[k])

    with pytest.raises(NotImplementedError):
        paraphrase_resume_fields(fields, use_llm=True)

    jd_fields = extract_jd_fields({"title": "NLP Engineer", "description": "Build BERT", "required_skills": ["Python"], "responsibilities": ["Train models"]})
    assert set(jd_fields.keys()) == set(JD_FIELDS)

    agg = HierarchicalFieldAggregator(hidden_dim=32, out_dim=32, num_layers=1, nhead=4, use_hierarchical=True)
    jd_v = agg(torch.randn(4, 3, 32), torch.tensor([[4, 5, 6]] * 4), torch.ones(4, 3))
    pos_v = agg(torch.randn(4, 4, 32), torch.tensor([[0, 1, 2, 3]] * 4), torch.ones(4, 4))
    para_v = agg(torch.randn(4, 4, 32), torch.tensor([[0, 1, 2, 3]] * 4), torch.ones(4, 4))
    neg_v = agg(torch.randn(8, 4, 32), torch.tensor([[0, 1, 2, 3]] * 8), torch.ones(8, 4)).view(4, 2, 32)

    assert jd_v.shape == (4, 32)
    assert torch.allclose(torch.norm(jd_v, dim=-1), torch.ones(4), atol=1e-4)

    loss, info_nce, align = multiview_contrastive_loss(jd_v, pos_v, neg_v, para_v)
    assert loss.item() > 0.0 and info_nce.item() > 0.0 and align.item() >= 0.0
    loss.backward()
    assert any(p.grad is not None for p in agg.parameters())
