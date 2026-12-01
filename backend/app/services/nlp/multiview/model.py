"""
Simplified reproduction of Ceovic et al. (IEEE Access 2026):
- Structured multi-field resumes (summary, skills, experience, education) and JDs
- Shared BERT dual-encoder per field
- Learnable role-aware field-type embeddings
- Lightweight 2-layer Transformer hierarchical aggregator + L2-normalized projection
- InfoNCE contrastive loss + hard negatives + multiview MSE paraphrase alignment loss
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.app.services.ingestion.resume_parser import resume_parser

logger = logging.getLogger("app.services.nlp.multiview.model")

RESUME_FIELDS: Tuple[str, ...] = ("summary", "skills", "experience", "education")
JD_FIELDS: Tuple[str, ...] = ("title_desc", "required_skills", "responsibilities")
ALL_FIELDS: Tuple[str, ...] = RESUME_FIELDS + JD_FIELDS
FIELD_TO_ID: Dict[str, int] = {name: idx for idx, name in enumerate(ALL_FIELDS)}


def extract_resume_fields(raw_text: str) -> Dict[str, str]:
    """Segments raw resume text into the 4 canonical fields used by the multiview encoder."""
    sections = resume_parser._segment_sections(raw_text or "")
    exp_text = sections.experience_projects or sections.other or raw_text or ""
    return {
        "summary": sections.summary or (raw_text[:250] if raw_text else ""),
        "skills": sections.skills or "",
        "experience": exp_text,
        "education": sections.education or "",
    }


def extract_jd_fields(jd_data: Dict[str, Any]) -> Dict[str, str]:
    """Extracts the 3 canonical JD fields (title+description, required skills, responsibilities)."""
    title = jd_data.get("title", "")
    desc = jd_data.get("description", "")
    req = ", ".join(jd_data.get("required_skills", []))
    pref = ", ".join(jd_data.get("preferred_skills", []))
    skills_str = f"Required: {req}. Preferred: {pref}".strip() if (req or pref) else ""
    resp_str = " ".join(jd_data.get("responsibilities", []))
    return {
        "title_desc": f"{title}. {desc}".strip(". "),
        "required_skills": skills_str,
        "responsibilities": resp_str,
    }


class HierarchicalFieldAggregator(nn.Module):
    """
    Aggregates per-field BERT representations using learnable role-aware field embeddings
    and a single-layer Transformer encoder (matching Ceovic et al. Section IV-A2:
    d_model=768, nhead=8, dropout=0.1) with residual projection, or mean-pool ablation
    when use_hierarchical=False.
    """

    def __init__(
        self,
        hidden_dim: int = 768,
        out_dim: int = 768,
        num_layers: int = 1,
        nhead: int = 8,
        dropout: float = 0.1,
        use_hierarchical: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        self.use_hierarchical = use_hierarchical

        # Role-aware learnable field-type embeddings (summary, skills, experience, education, jd fields)
        self.field_type_emb = nn.Embedding(len(ALL_FIELDS), hidden_dim)
        nn.init.normal_(self.field_type_emb.weight, mean=0.0, std=0.02)

        if self.use_hierarchical:
            enc_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=nhead,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
            )
            self.transformer = nn.TransformerEncoder(
                enc_layer, num_layers=num_layers, enable_nested_tensor=False
            )
        else:
            self.transformer = None

        self.proj = nn.Linear(hidden_dim, out_dim)
        if hidden_dim == out_dim:
            nn.init.eye_(self.proj.weight)
            nn.init.zeros_(self.proj.bias)

    def forward(
        self,
        field_vecs: torch.Tensor,
        field_ids: torch.Tensor,
        field_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            field_vecs: (B, F, D) float tensor of field embeddings
            field_ids:  (B, F) long tensor of field type IDs
            field_mask: (B, F) bool/float tensor (1.0 = non-empty field, 0.0 = empty)
        Returns:
            (B, out_dim) L2-normalized document representations
        """
        mask_f = field_mask.float()
        all_empty = mask_f.sum(dim=1) == 0
        if all_empty.any():
            mask_f = mask_f.clone()
            mask_f[all_empty, 0] = 1.0

        weights = mask_f.unsqueeze(-1)
        base_pooled = (field_vecs * weights).sum(dim=1) / torch.clamp(weights.sum(dim=1), min=1e-9)

        role_emb = self.field_type_emb(field_ids)
        x = field_vecs + role_emb

        if self.use_hierarchical and self.transformer is not None:
            pad_mask = mask_f == 0
            x = self.transformer(x, src_key_padding_mask=pad_mask)
            pooled = (x * weights).sum(dim=1) / torch.clamp(weights.sum(dim=1), min=1e-9)
            out = self.proj(pooled)
            if self.hidden_dim == self.out_dim:
                out = 0.5 * base_pooled + 0.5 * out
        else:
            out = self.proj(base_pooled)

        return F.normalize(out, p=2, dim=-1)


class MultiviewDualEncoder(nn.Module):
    """
    Shared transformer field encoder + HierarchicalFieldAggregator.
    Supports both end-to-end text encoding (on GPU/Colab) and pre-encoded field vectors (for CPU).
    """

    def __init__(
        self,
        backbone_name: str = "bert-base-uncased",
        out_dim: int = 256,
        num_layers: int = 2,
        nhead: int = 8,
        dropout: float = 0.1,
        use_hierarchical: bool = True,
        load_backbone: bool = True,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.tokenizer = None
        self.backbone = None
        hidden_dim = 768

        if load_backbone:
            from transformers import AutoModel, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(backbone_name)
            self.backbone = AutoModel.from_pretrained(backbone_name)
            if hasattr(self.backbone.config, "hidden_size"):
                hidden_dim = int(self.backbone.config.hidden_size)

        self.aggregator = HierarchicalFieldAggregator(
            hidden_dim=hidden_dim,
            out_dim=out_dim,
            num_layers=num_layers,
            nhead=nhead,
            dropout=dropout,
            use_hierarchical=use_hierarchical,
        )

    def encode_field_texts(
        self,
        texts: List[str],
        max_length: int = 128,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Encodes a flat batch of field strings with mean pooling + L2 norm."""
        assert self.backbone is not None and self.tokenizer is not None
        dev = device or next(self.backbone.parameters()).device
        encoded = self.tokenizer(
            [t if (t and t.strip()) else "" for t in texts],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded = {k: v.to(dev) for k, v in encoded.items()}
        outputs = self.backbone(**encoded)
        tok_emb = outputs.last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).expand(tok_emb.size()).float()
        pooled = (tok_emb * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
        return F.normalize(pooled, p=2, dim=-1)

    def forward_fields(
        self,
        field_dicts: List[Dict[str, str]],
        field_order: Tuple[str, ...],
        max_length: int = 128,
    ) -> torch.Tensor:
        """End-to-end forward pass from list of field dicts -> (B, out_dim) vectors."""
        dev = next(self.aggregator.parameters()).device
        flat_texts: List[str] = []
        mask_rows: List[List[float]] = []
        id_row = [FIELD_TO_ID[f] for f in field_order]

        for d in field_dicts:
            row_m = []
            for f in field_order:
                val = (d.get(f) or "").strip()
                flat_texts.append(val)
                row_m.append(1.0 if val else 0.0)
            mask_rows.append(row_m)

        flat_vecs = self.encode_field_texts(flat_texts, max_length=max_length, device=dev)
        bsz = len(field_dicts)
        n_fields = len(field_order)
        field_vecs = flat_vecs.view(bsz, n_fields, -1)
        field_ids = torch.tensor([id_row] * bsz, dtype=torch.long, device=dev)
        field_mask = torch.tensor(mask_rows, dtype=torch.float32, device=dev)
        return self.aggregator(field_vecs, field_ids, field_mask)


def multiview_contrastive_loss(
    jd_vecs: torch.Tensor,
    pos_res_vecs: torch.Tensor,
    neg_res_vecs: Optional[torch.Tensor] = None,
    para_pos_vecs: Optional[torch.Tensor] = None,
    temperature: float = 0.1,
    lambda_align: float = 0.5,
    use_hard_negatives: bool = True,
    use_alignment: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    InfoNCE contrastive loss with in-batch negatives, optional mined hard negatives,
    and optional multiview MSE paraphrase alignment loss:
        L_total = L_InfoNCE + lambda_align * L_align
    """
    bsz = jd_vecs.shape[0]
    # In-batch similarity matrix (B, B): diagonal is positive pair
    sim_matrix = torch.matmul(jd_vecs, pos_res_vecs.T) / temperature

    if use_hard_negatives and neg_res_vecs is not None and neg_res_vecs.numel() > 0:
        # neg_res_vecs: (B, H, D) -> hard_logits: (B, H)
        hard_logits = torch.bmm(neg_res_vecs, jd_vecs.unsqueeze(-1)).squeeze(-1) / temperature
        logits = torch.cat([sim_matrix, hard_logits], dim=1)
    else:
        logits = sim_matrix

    targets = torch.arange(bsz, dtype=torch.long, device=jd_vecs.device)
    info_nce = F.cross_entropy(logits, targets)

    if use_alignment and para_pos_vecs is not None:
        align_loss = F.mse_loss(pos_res_vecs, para_pos_vecs)
    else:
        align_loss = torch.zeros((), dtype=jd_vecs.dtype, device=jd_vecs.device)

    total_loss = info_nce + (lambda_align * align_loss)
    return total_loss, info_nce, align_loss


class MultiviewEmbeddingService:
    """
    Inference wrapper loading a saved multiview checkpoint from models/multiview/
    for backend EMBEDDING_BACKEND=finetuned.
    """

    def __init__(self, checkpoint_path: Path):
        self.checkpoint_path = Path(checkpoint_path)
        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Multiview checkpoint not found: {self.checkpoint_path}")

        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        self.backbone_name = cfg["backbone_name"]
        self.out_dim = int(cfg["out_dim"])
        self.dim = self.out_dim
        self.max_length = int(cfg.get("max_length", 128))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = MultiviewDualEncoder(
            backbone_name=self.backbone_name,
            out_dim=self.out_dim,
            num_layers=int(cfg.get("num_layers", 2)),
            nhead=int(cfg.get("nhead", 8)),
            dropout=float(cfg.get("dropout", 0.1)),
            use_hierarchical=bool(cfg.get("use_hierarchical", True)),
            load_backbone=True,
        )
        self.model.aggregator.load_state_dict(ckpt["aggregator_state_dict"])
        if ckpt.get("backbone_state_dict"):
            self.model.backbone.load_state_dict(ckpt["backbone_state_dict"], strict=False)
        self.model.to(self.device)
        self.model.eval()
        logger.info(f"Loaded MultiviewEmbeddingService from {self.checkpoint_path} (dim={self.dim})")

    def encode_resume(self, raw_text: str) -> np.ndarray:
        if not raw_text or not raw_text.strip():
            return np.zeros(self.dim, dtype=np.float32)
        fields = extract_resume_fields(raw_text)
        with torch.no_grad():
            vec = self.model.forward_fields([fields], RESUME_FIELDS, max_length=self.max_length)
        return vec[0].cpu().numpy().astype(np.float32)

    def encode_jd(self, jd_data: Dict[str, Any]) -> np.ndarray:
        fields = extract_jd_fields(jd_data)
        with torch.no_grad():
            vec = self.model.forward_fields([fields], JD_FIELDS, max_length=self.max_length)
        return vec[0].cpu().numpy().astype(np.float32)

    def encode_text(self, text: str) -> np.ndarray:
        """Generic text encoding via summary/experience multiview fields."""
        if not text or not text.strip():
            return np.zeros(self.dim, dtype=np.float32)
        fields = extract_resume_fields(text)
        with torch.no_grad():
            vec = self.model.forward_fields([fields], RESUME_FIELDS, max_length=self.max_length)
        return vec[0].cpu().numpy().astype(np.float32)
