import logging
from typing import List, Optional, Union
import numpy as np

logger = logging.getLogger("app.services.nlp.bert_encoder")


class BertEncoder:
    """
    Hugging Face bert-base-uncased contextual encoder:
    BERT tokenizer -> transformer forward pass -> attention-masked mean pooling -> L2 normalization (768-d).
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        max_length: int = 512,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.dim = 768
        self.tokenizer = None
        self.model = None
        self.device = device
        self._load_model()

    def _load_model(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModel.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        if hasattr(self.model.config, "hidden_size"):
            self.dim = int(self.model.config.hidden_size)
        logger.info(f"Loaded BertEncoder '{self.model_name}' (dim={self.dim}, device={self.device})")

    def encode(
        self,
        texts: Union[str, List[str]],
        batch_size: int = 16,
    ) -> np.ndarray:
        """
        Encodes a string -> (768,) or list of strings -> (N, 768) L2-normalized float32 numpy array.
        """
        import torch

        single_input = isinstance(texts, str)
        items = [texts] if single_input else list(texts)

        if not items:
            return np.zeros((0, self.dim), dtype=np.float32)

        all_embeddings: List[np.ndarray] = []
        for start in range(0, len(items), batch_size):
            batch = [t if (t and t.strip()) else "" for t in items[start : start + batch_size]]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            with torch.no_grad():
                outputs = self.model(**encoded)
                token_embeddings = outputs.last_hidden_state  # (B, L, D)
                attention_mask = encoded["attention_mask"]  # (B, L)
                mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
                summed = torch.sum(token_embeddings * mask, dim=1)
                counts = torch.clamp(mask.sum(dim=1), min=1e-9)
                mean_pooled = summed / counts
                normalized = torch.nn.functional.normalize(mean_pooled, p=2, dim=1)
                vecs = normalized.cpu().numpy().astype(np.float32)

            # Zero out empty string inputs explicitly
            for i, txt in enumerate(batch):
                if not txt.strip():
                    vecs[i] = np.zeros(self.dim, dtype=np.float32)
            all_embeddings.append(vecs)

        stacked = np.vstack(all_embeddings)
        return stacked[0] if single_input else stacked
