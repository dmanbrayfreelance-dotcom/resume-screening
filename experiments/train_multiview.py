"""
Trains and evaluates the simplified IEEE base-paper reproduction (Ceovic et al. 2026):
  - Structured multi-field resumes & JDs
  - Shared bert-base-uncased field encoder
  - Role-aware field embeddings + 2-layer Transformer hierarchical aggregator
  - InfoNCE contrastive loss + BM25-mined hard negatives + offline paraphrase MSE alignment
  - Full 5-fold GroupKFold evaluation + 4-variant ablation study

Usage:
    python experiments/train_multiview.py --quick
    python experiments/train_multiview.py --full
    python experiments/train_multiview.py --full --finetune-backbone   # Recommended on Colab T4 GPU
"""

import argparse
import csv
import json
import random
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml
from rank_bm25 import BM25Okapi

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.nlp.multiview.augmenter import paraphrase_resume_fields
from backend.app.services.nlp.multiview.model import (
    FIELD_TO_ID,
    JD_FIELDS,
    RESUME_FIELDS,
    HierarchicalFieldAggregator,
    MultiviewDualEncoder,
    extract_jd_fields,
    extract_resume_fields,
    multiview_contrastive_loss,
)
from backend.app.services.nlp.preprocessor import nlp_preprocessor
from experiments.metrics import (
    aggregate_fold_metrics,
    compute_classification_metrics,
    compute_ranking_metrics,
    tune_threshold_on_train,
)

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], List[Dict[str, Any]], Dict[str, Any]]:
    with open(DATA_DIR / "dataset" / "jds.json", "r", encoding="utf-8") as f:
        jds_by_id = {j["job_id"]: j for j in json.load(f)}

    with open(DATA_DIR / "labels.csv", "r", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    for row in labels:
        row["relevance"] = int(row["relevance"])
        row["fold"] = int(row["fold"])

    resumes_by_id: Dict[str, str] = {}
    resumes_dir = DATA_DIR / "dataset" / "resumes"
    for row in labels:
        rid = row["resume_id"]
        if rid not in resumes_by_id:
            resumes_by_id[rid] = (resumes_dir / f"{rid}.txt").read_text(encoding="utf-8")

    with open(DATA_DIR / "splits" / "group_kfold_5.json", "r", encoding="utf-8") as f:
        splits = json.load(f)

    return jds_by_id, resumes_by_id, labels, splits


def _build_or_load_field_cache(
    backbone_name: str,
    max_length: int,
    res_fields: Dict[str, Dict[str, str]],
    para_fields: Dict[str, Dict[str, str]],
    jd_fields: Dict[str, Dict[str, str]],
    cache_path: Path,
    subset_rids: Optional[set] = None,
    subset_jids: Optional[set] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """
    Encodes each unique non-empty field string once with length-sorted dynamic batching
    and caches tensors on disk for fast CPU 5-fold + ablation training.
    """
    if cache_path.exists() and subset_rids is None:
        print(f"[INFO] Loading cached BERT field vectors from {cache_path}...", flush=True)
        return torch.load(cache_path, map_location="cpu", weights_only=False)

    from transformers import AutoModel, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Encoding structured fields with '{backbone_name}' on {device} (max_length={max_length})...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(backbone_name)
    model = AutoModel.from_pretrained(backbone_name).to(device)
    model.eval()
    hidden_dim = int(model.config.hidden_size)

    # Collect unique texts
    unique_texts: List[str] = []
    seen = set()

    def _collect(mapping: Dict[str, Dict[str, str]], allowed: Optional[set]):
        for key, fdict in mapping.items():
            if allowed is not None and key not in allowed:
                continue
            for val in fdict.values():
                s = val.strip()
                if s and s not in seen:
                    seen.add(s)
                    unique_texts.append(s)

    _collect(res_fields, subset_rids)
    _collect(para_fields, subset_rids)
    _collect(jd_fields, subset_jids)

    # Sort by length so padding inside batches is minimal (2-3x faster on CPU)
    unique_texts.sort(key=len)
    vec_map: Dict[str, torch.Tensor] = {"": torch.zeros(hidden_dim, dtype=torch.float32)}

    t0 = time.perf_counter()
    batch_size = 64
    for start in range(0, len(unique_texts), batch_size):
        batch = unique_texts[start : start + batch_size]
        enc = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).expand(out.size()).float()
            pooled = (out * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=-1).cpu()
        for txt, vec in zip(batch, normed):
            vec_map[txt] = vec
        print(f"  encoded {min(start + batch_size, len(unique_texts))}/{len(unique_texts)} unique fields...", flush=True)

    print(f"[INFO] Field encoding finished in {time.perf_counter() - t0:.2f}s.", flush=True)

    def _pack(mapping: Dict[str, Dict[str, str]], field_order: Tuple[str, ...], allowed: Optional[set]):
        out_dict: Dict[str, torch.Tensor] = {}
        for k, fdict in mapping.items():
            if allowed is not None and k not in allowed:
                continue
            vecs = torch.stack([vec_map[(fdict.get(f) or "").strip()] for f in field_order], dim=0)
            masks = torch.tensor([1.0 if (fdict.get(f) or "").strip() else 0.0 for f in field_order], dtype=torch.float32)
            out_dict[k] = {"vecs": vecs, "mask": masks}
        return out_dict

    payload = {
        "hidden_dim": hidden_dim,
        "res": _pack(res_fields, RESUME_FIELDS, subset_rids),
        "para": _pack(para_fields, RESUME_FIELDS, subset_rids),
        "jd": _pack(jd_fields, JD_FIELDS, subset_jids),
    }

    if subset_rids is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, cache_path)
    return payload


def _mine_hard_negatives(
    train_rows: List[Dict[str, Any]],
    jds_by_id: Dict[str, Dict[str, Any]],
    resumes_by_id: Dict[str, str],
    k: int = 2,
) -> Dict[str, List[str]]:
    """
    Mines top-K BM25-scoring irrelevant (relevance == 0) resumes per JD strictly within train_rows.
    """
    neg_rows = [r for r in train_rows if r["relevance"] == 0]
    if not neg_rows:
        return {}

    neg_tokens = [nlp_preprocessor.preprocess(resumes_by_id[r["resume_id"]]).lemmatized_tokens for r in neg_rows]
    bm25 = BM25Okapi(neg_tokens)

    hard_map: Dict[str, List[str]] = {}
    train_jd_ids = sorted({r["jd_id"] for r in train_rows})
    for jid in train_jd_ids:
        jd = jds_by_id[jid]
        jd_txt = f"{jd.get('title', '')} {jd.get('description', '')} {' '.join(jd.get('required_skills', []))}"
        q_tokens = nlp_preprocessor.preprocess(jd_txt).lemmatized_tokens
        scores = bm25.get_scores(q_tokens)
        ranked_indices = np.argsort(scores)[::-1]
        chosen: List[str] = []
        # Prefer hard negatives paired to this JD or top BM25 global negatives
        for idx in ranked_indices:
            rid = neg_rows[int(idx)]["resume_id"]
            if rid not in chosen:
                chosen.append(rid)
            if len(chosen) >= k:
                break
        hard_map[jid] = chosen
    return hard_map


def _run_cached_fold(
    fold_idx: int,
    train_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
    jds_by_id: Dict[str, Dict[str, Any]],
    resumes_by_id: Dict[str, str],
    cache: Dict[str, Any],
    cfg: Dict[str, Any],
    use_alignment: bool = True,
    use_hard_negatives: bool = True,
    use_hierarchical: bool = True,
    epochs: Optional[int] = None,
) -> Tuple[Dict[str, float], Dict[str, Any]]:
    """Trains HierarchicalFieldAggregator on cached BERT field vectors for a single fold."""
    seed = int(cfg["seed"]) + fold_idx
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    hidden_dim = int(cache["hidden_dim"])
    aggregator = HierarchicalFieldAggregator(
        hidden_dim=hidden_dim,
        out_dim=int(cfg["out_dim"]),
        num_layers=int(cfg["num_layers"]),
        nhead=int(cfg["nhead"]),
        dropout=float(cfg["dropout"]),
        use_hierarchical=use_hierarchical,
    ).to(device)

    opt = torch.optim.AdamW(
        aggregator.parameters(),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )

    pos_rows = [r for r in train_rows if r["relevance"] >= 1]
    hard_map = _mine_hard_negatives(
        train_rows, jds_by_id, resumes_by_id, k=int(cfg["hard_negatives_k"])
    )

    jd_id_tensor = torch.tensor([FIELD_TO_ID[f] for f in JD_FIELDS], dtype=torch.long, device=device)
    res_id_tensor = torch.tensor([FIELD_TO_ID[f] for f in RESUME_FIELDS], dtype=torch.long, device=device)

    n_epochs = epochs if epochs is not None else int(cfg["epochs"])
    batch_size = int(cfg["batch_size"])
    temp = float(cfg["temperature"])
    lam = float(cfg["lambda_align"]) if use_alignment else 0.0

    def _batch_agg(keys: List[str], section_name: str, field_ids_row: torch.Tensor) -> torch.Tensor:
        vecs = torch.stack([cache[section_name][k]["vecs"] for k in keys], dim=0).to(device)
        masks = torch.stack([cache[section_name][k]["mask"] for k in keys], dim=0).to(device)
        ids = field_ids_row.unsqueeze(0).expand(len(keys), -1)
        return aggregator(vecs, ids, masks)

    rng = random.Random(seed)
    aggregator.train()
    for _ in range(n_epochs):
        shuffled = list(pos_rows)
        rng.shuffle(shuffled)
        for s in range(0, len(shuffled), batch_size):
            batch = shuffled[s : s + batch_size]
            if len(batch) < 2:
                continue
            b_jids = [r["jd_id"] for r in batch]
            b_rids = [r["resume_id"] for r in batch]

            jd_vecs = _batch_agg(b_jids, "jd", jd_id_tensor)
            pos_vecs = _batch_agg(b_rids, "res", res_id_tensor)
            para_vecs = _batch_agg(b_rids, "para", res_id_tensor) if use_alignment else None

            neg_tensor = None
            if use_hard_negatives and hard_map:
                h_k = int(cfg["hard_negatives_k"])
                flat_negs: List[str] = []
                valid_hard = True
                for jid in b_jids:
                    negs = hard_map.get(jid, [])[:h_k]
                    if len(negs) < h_k:
                        valid_hard = False
                        break
                    flat_negs.extend(negs)
                if valid_hard and len(flat_negs) == len(b_jids) * h_k:
                    neg_flat_vecs = _batch_agg(flat_negs, "res", res_id_tensor)
                    neg_tensor = neg_flat_vecs.view(len(batch), h_k, -1)

            loss, _, _ = multiview_contrastive_loss(
                jd_vecs=jd_vecs,
                pos_res_vecs=pos_vecs,
                neg_res_vecs=neg_tensor,
                para_pos_vecs=para_vecs,
                temperature=temp,
                lambda_align=lam,
                use_hard_negatives=use_hard_negatives,
                use_alignment=use_alignment,
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(aggregator.parameters(), 1.0)
            opt.step()

    # Evaluate on train (for threshold tuning) and test fold
    aggregator.eval()
    tracemalloc.start()
    t0 = time.perf_counter()
    with torch.no_grad():
        def _score_rows(rows: List[Dict[str, Any]]) -> List[float]:
            j_vecs = _batch_agg([r["jd_id"] for r in rows], "jd", jd_id_tensor)
            r_vecs = _batch_agg([r["resume_id"] for r in rows], "res", res_id_tensor)
            sims = torch.sum(j_vecs * r_vecs, dim=-1).clamp(0.0, 1.0)
            return sims.cpu().tolist()

        train_scores = _score_rows(train_rows)
        test_scores = _score_rows(test_rows)
    eval_elapsed = time.perf_counter() - t0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    train_rels = [r["relevance"] for r in train_rows]
    test_jds = [r["jd_id"] for r in test_rows]
    test_rels = [r["relevance"] for r in test_rows]

    thr = tune_threshold_on_train(train_scores, train_rels)
    metrics = {
        **compute_ranking_metrics(test_jds, test_scores, test_rels),
        **compute_classification_metrics(test_scores, test_rels, thr),
        "latency_sec_per_resume": eval_elapsed / max(len(test_rows), 1),
        "peak_memory_mb": peak_bytes / (1024 * 1024),
    }
    state = {k: v.cpu() for k, v in aggregator.state_dict().items()}
    return metrics, state


def _run_end_to_end_fold(
    fold_idx: int,
    train_rows: List[Dict[str, Any]],
    test_rows: List[Dict[str, Any]],
    jds_by_id: Dict[str, Dict[str, Any]],
    resumes_by_id: Dict[str, str],
    res_fields: Dict[str, Dict[str, str]],
    para_fields: Dict[str, Dict[str, str]],
    jd_fields: Dict[str, Dict[str, str]],
    cfg: Dict[str, Any],
    epochs: int,
) -> Tuple[Dict[str, float], Dict[str, Any], Dict[str, Any]]:
    """End-to-end training unfreezing top 2 BERT layers (for Colab T4 GPU / --finetune-backbone)."""
    seed = int(cfg["seed"]) + fold_idx
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiviewDualEncoder(
        backbone_name=cfg["backbone_name"],
        out_dim=int(cfg["out_dim"]),
        num_layers=int(cfg["num_layers"]),
        nhead=int(cfg["nhead"]),
        dropout=float(cfg["dropout"]),
        use_hierarchical=True,
        load_backbone=True,
    ).to(device)

    # Freeze lower encoder layers so Colab T4 trains quickly without overfitting
    for name, param in model.backbone.named_parameters():
        if not any(tag in name for tag in ("layer.10", "layer.11", "pooler")):
            param.requires_grad = False

    opt = torch.optim.AdamW(
        [
            {"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": float(cfg["backbone_lr"])},
            {"params": model.aggregator.parameters(), "lr": float(cfg["lr"])},
        ],
        weight_decay=float(cfg["weight_decay"]),
    )

    pos_rows = [r for r in train_rows if r["relevance"] >= 1]
    hard_map = _mine_hard_negatives(
        train_rows, jds_by_id, resumes_by_id, k=int(cfg["hard_negatives_k"])
    )
    rng = random.Random(seed)
    batch_size = max(4, min(8, int(cfg["batch_size"])))
    max_len = int(cfg["max_length"])

    model.train()
    for _ in range(epochs):
        shuffled = list(pos_rows)
        rng.shuffle(shuffled)
        for s in range(0, len(shuffled), batch_size):
            batch = shuffled[s : s + batch_size]
            if len(batch) < 2:
                continue
            b_jids = [r["jd_id"] for r in batch]
            b_rids = [r["resume_id"] for r in batch]

            jd_vecs = model.forward_fields([jd_fields[j] for j in b_jids], JD_FIELDS, max_length=max_len)
            pos_vecs = model.forward_fields([res_fields[r] for r in b_rids], RESUME_FIELDS, max_length=max_len)
            para_vecs = model.forward_fields([para_fields[r] for r in b_rids], RESUME_FIELDS, max_length=max_len)

            h_k = int(cfg["hard_negatives_k"])
            flat_negs: List[Dict[str, str]] = []
            for jid in b_jids:
                negs = hard_map.get(jid, [])[:h_k]
                while len(negs) < h_k:
                    negs.append(b_rids[0])
                flat_negs.extend(res_fields[n] for n in negs)
            neg_vecs = model.forward_fields(flat_negs, RESUME_FIELDS, max_length=max_len).view(len(batch), h_k, -1)

            loss, _, _ = multiview_contrastive_loss(
                jd_vecs=jd_vecs,
                pos_res_vecs=pos_vecs,
                neg_res_vecs=neg_vecs,
                para_pos_vecs=para_vecs,
                temperature=float(cfg["temperature"]),
                lambda_align=float(cfg["lambda_align"]),
            )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        def _score(rows: List[Dict[str, Any]]) -> List[float]:
            out: List[float] = []
            for s in range(0, len(rows), 16):
                chunk = rows[s : s + 16]
                jv = model.forward_fields([jd_fields[r["jd_id"]] for r in chunk], JD_FIELDS, max_length=max_len)
                rv = model.forward_fields([res_fields[r["resume_id"]] for r in chunk], RESUME_FIELDS, max_length=max_len)
                out.extend(torch.sum(jv * rv, dim=-1).clamp(0.0, 1.0).cpu().tolist())
            return out

        tr_scores = _score(train_rows)
        te_scores = _score(test_rows)
    elapsed = time.perf_counter() - t0

    thr = tune_threshold_on_train(tr_scores, [r["relevance"] for r in train_rows])
    metrics = {
        **compute_ranking_metrics([r["jd_id"] for r in test_rows], te_scores, [r["relevance"] for r in test_rows]),
        **compute_classification_metrics(te_scores, [r["relevance"] for r in test_rows], thr),
        "latency_sec_per_resume": elapsed / max(len(test_rows), 1),
        "peak_memory_mb": 0.0,
    }
    agg_state = {k: v.cpu() for k, v in model.aggregator.state_dict().items()}
    bb_state = {k: v.cpu() for k, v in model.backbone.state_dict().items()}
    return metrics, agg_state, bb_state


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate simplified IEEE multiview model.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Fast smoke test on subset and 1 fold.")
    mode.add_argument("--full", action="store_true", help="Full 5-fold GroupKFold + ablation study.")
    parser.add_argument("--config", type=str, default=str(ROOT_DIR / "experiments" / "configs" / "multiview.yaml"))
    parser.add_argument("--finetune-backbone", action="store_true", help="End-to-end top-layer BERT fine-tuning (GPU/Colab).")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = ROOT_DIR / cfg["checkpoint_dir"]
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    jds_by_id, resumes_by_id, labels, splits = _load_data()
    res_fields = {rid: extract_resume_fields(txt) for rid, txt in resumes_by_id.items()}
    para_fields = {
        rid: paraphrase_resume_fields(fdict, seed=int(cfg["seed"]) + idx, use_llm=bool(cfg["use_llm_paraphrase"]))
        for idx, (rid, fdict) in enumerate(res_fields.items())
    }
    jd_fields = {jid: extract_jd_fields(jd) for jid, jd in jds_by_id.items()}

    if args.quick:
        quick_cfg = cfg["quick"]
        fold_indices = [0]
        epochs = int(quick_cfg["epochs"])
        max_jds = max(3, int(quick_cfg["max_jds"]))
        n_test_q = max(1, max_jds // 2)
        n_train_q = max_jds - n_test_q
        test_jids_f0 = set(splits["folds"]["fold_0"]["test_jds"][:n_test_q])
        train_jids_f0 = set(splits["folds"]["fold_0"]["train_jds"][:n_train_q])
        allowed_jids = test_jids_f0 | train_jids_f0
        active_labels = [r for r in labels if r["jd_id"] in allowed_jids]
        allowed_rids = {r["resume_id"] for r in active_labels}
    else:
        fold_indices = list(range(5))
        epochs = int(cfg["epochs"])
        active_labels = labels
        allowed_jids = None
        allowed_rids = None

    if args.finetune_backbone:
        fold_metrics = []
        best_map = -1.0
        best_payload = None
        for f_idx in fold_indices:
            tr = [r for r in active_labels if r["fold"] != f_idx]
            te = [r for r in active_labels if r["fold"] == f_idx]
            print(f"[INFO] Fine-tuning end-to-end on fold_{f_idx}...", flush=True)
            m, agg_s, bb_s = _run_end_to_end_fold(
                f_idx, tr, te, jds_by_id, resumes_by_id, res_fields, para_fields, jd_fields, cfg, epochs
            )
            fold_metrics.append(m)
            if m["map"] > best_map:
                best_map = m["map"]
                best_payload = {"aggregator_state_dict": agg_s, "backbone_state_dict": bb_s}

        ckpt_path = ckpt_dir / cfg["checkpoint_filename"]
        torch.save({"config": cfg, **best_payload}, ckpt_path)
        mv_out = {
            "protocol": "5-fold GroupKFold (end-to-end fine-tuned)" if not args.quick else "quick smoke",
            "aggregated": aggregate_fold_metrics(fold_metrics),
            "folds": fold_metrics,
            "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)),
        }
        with open(ROOT_DIR / cfg["results_path"], "w", encoding="utf-8") as f:
            json.dump(mv_out, f, indent=2)
        return

    # Cached BERT field representation mode (fast CPU 5-fold + ablations)
    cache_path = ckpt_dir / "field_cache_bert.pt"
    cache = _build_or_load_field_cache(
        backbone_name=cfg["backbone_name"],
        max_length=int(cfg["max_length"]),
        res_fields=res_fields,
        para_fields=para_fields,
        jd_fields=jd_fields,
        cache_path=cache_path,
        subset_rids=allowed_rids,
        subset_jids=allowed_jids,
    )

    ablation_specs = [
        ("full_model", True, True, True),
        ("minus_alignment_loss", False, True, True),
        ("minus_hard_negatives", True, False, True),
        ("minus_hierarchical_agg", True, True, False),
    ]
    if args.quick:
        ablation_specs = ablation_specs[:1]

    ablation_results: Dict[str, Any] = {}
    best_full_map = -1.0
    best_full_state = None
    full_fold_metrics: List[Dict[str, float]] = []

    for variant_name, use_align, use_hard, use_hier in ablation_specs:
        print(f"[INFO] Running multiview variant: {variant_name} ({len(fold_indices)} folds)...", flush=True)
        v_folds: List[Dict[str, float]] = []
        for f_idx in fold_indices:
            tr = [r for r in active_labels if r["fold"] != f_idx]
            te = [r for r in active_labels if r["fold"] == f_idx]
            m, state = _run_cached_fold(
                fold_idx=f_idx,
                train_rows=tr,
                test_rows=te,
                jds_by_id=jds_by_id,
                resumes_by_id=resumes_by_id,
                cache=cache,
                cfg=cfg,
                use_alignment=use_align,
                use_hard_negatives=use_hard,
                use_hierarchical=use_hier,
                epochs=epochs,
            )
            v_folds.append(m)
            if variant_name == "full_model" and m["map"] > best_full_map:
                best_full_map = m["map"]
                best_full_state = state

        agg = aggregate_fold_metrics(v_folds)
        ablation_results[variant_name] = {"aggregated": agg, "folds": v_folds}
        if variant_name == "full_model":
            full_fold_metrics = v_folds
        print(
            f"  -> {variant_name:24s} | MAP={agg['map']['mean']:.4f}±{agg['map']['std']:.4f} | "
            f"nDCG@10={agg['ndcg_10']['mean']:.4f} | P@1={agg['p_at_1']['mean']:.4f} | "
            f"F1={agg['f1']['mean']:.4f}±{agg['f1']['std']:.4f} | Acc={agg['accuracy']['mean']:.4f}",
            flush=True,
        )

    ckpt_path = ckpt_dir / cfg["checkpoint_filename"]
    torch.save(
        {
            "config": {**cfg, "use_hierarchical": True},
            "aggregator_state_dict": best_full_state,
            "backbone_state_dict": None,
        },
        ckpt_path,
    )
    print(f"[INFO] Saved best multiview checkpoint to {ckpt_path}", flush=True)

    multiview_payload = {
        "protocol": "5-fold GroupKFold by jd_id (cached bert-base-uncased field encoder + trained hierarchical Transformer aggregator)"
        if not args.quick
        else "quick smoke test (fold_0 subset)",
        "backbone": cfg["backbone_name"],
        "hyperparameters": {
            "temperature": cfg["temperature"],
            "lambda_align": cfg["lambda_align"],
            "hard_negatives_k": cfg["hard_negatives_k"],
            "epochs": epochs,
            "lr": cfg["lr"],
        },
        "aggregated": ablation_results["full_model"]["aggregated"],
        "folds": full_fold_metrics,
        "checkpoint_path": str(ckpt_path.relative_to(ROOT_DIR)),
    }
    with open(ROOT_DIR / cfg["results_path"], "w", encoding="utf-8") as f:
        json.dump(multiview_payload, f, indent=2)

    if not args.quick:
        ablation_payload = {
            "protocol": "5-fold GroupKFold by jd_id ablation study",
            "variants": ablation_results,
        }
        with open(ROOT_DIR / cfg["ablation_path"], "w", encoding="utf-8") as f:
            json.dump(ablation_payload, f, indent=2)


if __name__ == "__main__":
    main()
