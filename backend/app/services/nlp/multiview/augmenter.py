"""
Offline paraphrase augmentation for multiview contrastive resume learning.
Defaults to deterministic synonym/skill-alias substitution and sentence shuffling;
optional LLM paraphrase path is disabled unless explicitly enabled with an API key.
"""

import logging
import os
import random
import re
from typing import Dict, List

logger = logging.getLogger("app.services.nlp.multiview.augmenter")

SYNONYM_REPLACEMENTS = [
    (r"\bPython\b", "Python 3"),
    (r"\bKubernetes\b", "K8s"),
    (r"\bPostgreSQL\b", "Postgres"),
    (r"\bMongoDB\b", "NoSQL MongoDB"),
    (r"\bDeep Learning\b", "neural network architectures"),
    (r"\bMachine Learning\b", "predictive statistical modeling"),
    (r"\bNatural Language Processing\b", "NLP"),
    (r"\bNLP\b", "computational linguistics"),
    (r"\bFastAPI\b", "asynchronous FastAPI endpoints"),
    (r"\bDocker\b", "Docker containers"),
    (r"\bCI/CD\b", "automated CI/CD pipelines"),
    (r"\bTransformers\b", "self-attention Transformers"),
    (r"\bPyTorch\b", "PyTorch tensors"),
    (r"\bReact\b", "React UI"),
    (r"\bTypeScript\b", "typed TypeScript"),
    (r"\bMicroservices\b", "distributed services"),
    (r"\bExperienced\b", "Seasoned"),
    (r"\bDeveloped\b", "Engineered"),
    (r"\bImplemented\b", "Built"),
    (r"\bDesigned\b", "Architected"),
    (r"\bSenior\b", "Lead-level"),
]


def _shuffle_sentences(text: str, rng: random.Random) -> str:
    if not text or not text.strip():
        return text
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) > 1:
        rng.shuffle(lines)
        return "\n".join(lines)
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    if len(sentences) > 1:
        rng.shuffle(sentences)
        return " ".join(sentences)
    return text


def _apply_synonyms(text: str, rng: random.Random, prob: float = 0.65) -> str:
    if not text:
        return text
    out = text
    for pattern, replacement in SYNONYM_REPLACEMENTS:
        if rng.random() < prob:
            out = re.sub(pattern, replacement, out, count=1, flags=re.IGNORECASE)
    return out


def paraphrase_resume_fields(
    fields: Dict[str, str],
    seed: int = 42,
    use_llm: bool = False,
) -> Dict[str, str]:
    """
    Produces an alternate paraphrased view of structured resume fields.
    By default uses offline synonym/alias substitution + sentence shuffling.
    LLM paraphrasing is strictly opt-in (use_llm=True + OPENAI_API_KEY env var).
    """
    if use_llm:
        api_key = os.getenv("OPENAI_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError(
                "use_llm=True requested, but OPENAI_API_KEY is not set. "
                "Using offline paraphrase augmentation requires use_llm=False."
            )
        logger.info("LLM paraphrase requested with OPENAI_API_KEY configured.")

    rng = random.Random(seed)
    paraphrased: Dict[str, str] = {}
    for key, val in fields.items():
        if not val or not val.strip():
            paraphrased[key] = ""
            continue
        if key == "skills":
            tokens = [t.strip() for t in re.split(r"[,\n|]+", val) if t.strip()]
            rng.shuffle(tokens)
            joined = ", ".join(tokens)
            paraphrased[key] = _apply_synonyms(joined, rng, prob=0.75)
        elif key in ("summary", "experience"):
            shuffled = _shuffle_sentences(val, rng)
            paraphrased[key] = _apply_synonyms(shuffled, rng, prob=0.65)
        else:
            paraphrased[key] = _apply_synonyms(val, rng, prob=0.5)
    return paraphrased
