"""Pytest configuration ensuring offline-safe execution without HuggingFace Hub hangs."""

import importlib.util
import os
import sys
import types
from unittest.mock import MagicMock

# Enforce offline mode and allow explicit test-mode hash fallback before backend imports
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["ALLOW_EMBEDDING_FALLBACK"] = "true"


class _OfflineStubSentenceTransformer:
    """Stub SentenceTransformer so tests never trigger network downloads or heavy model loads."""

    def __init__(self, *args, **kwargs):
        raise RuntimeError("SentenceTransformer disabled in offline test mode")


if importlib.util.find_spec("sentence_transformers") is None:
    stub_st = types.ModuleType("sentence_transformers")
    stub_st.SentenceTransformer = _OfflineStubSentenceTransformer
    sys.modules["sentence_transformers"] = stub_st
else:
    import sentence_transformers

    sentence_transformers.SentenceTransformer = _OfflineStubSentenceTransformer


if importlib.util.find_spec("transformers") is None:
    stub_tf = types.ModuleType("transformers")
    stub_tf.pipeline = MagicMock(
        side_effect=RuntimeError("Transformers pipeline disabled in offline test mode")
    )
    sys.modules["transformers"] = stub_tf
else:
    import transformers

    transformers.pipeline = MagicMock(
        side_effect=RuntimeError("Transformers pipeline disabled in offline test mode")
    )

    class _OfflineAutoStub:
        @classmethod
        def from_pretrained(cls, *args, **kwargs):
            raise RuntimeError("HuggingFace AutoModel/AutoTokenizer disabled in offline test mode")

    transformers.AutoTokenizer = _OfflineAutoStub
    transformers.AutoModel = _OfflineAutoStub
