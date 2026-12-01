"""
Evaluates all Phase 4 baselines on the 500x50 dataset using 5-fold GroupKFold splits:
  1. BM25 (rank-bm25)
  2. TF-IDF + cosine (scikit-learn)
  3. Word2Vec averaged embeddings + cosine (gensim if installed, else PyTorch Skip-Gram on train fold)
  4. Zero-shot bert-base-uncased (768-d mean-pooled + L2 norm)
  5. Zero-shot MiniLM (sentence-transformers/all-MiniLM-L6-v2)

Saves aggregated mean +- std metrics to results/baselines.json and results/baselines.csv.

Usage:
    python experiments/run_baselines.py --full
    python experiments/run_baselines.py --quick
"""

import argparse
import csv
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.nlp.bert_encoder import BertEncoder
from backend.app.services.nlp.preprocessor import nlp_preprocessor
from experiments.metrics import (
    aggregate_fold_metrics,
    compute_classification_metrics,
    compute_ranking_metrics,
    tune_threshold_on_train,
)

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


def _jd_to_text(jd: Dict[str, Any]) -> str:
    parts = [
        jd.get("title", ""),
        jd.get("description", ""),
        " ".join(jd.get("required_skills", [])),
        " ".join(jd.get("preferred_skills", [])),
        " ".join(jd.get("responsibilities", [])),
        jd.get("education_level", ""),
    ]
    return " ".join(p for p in parts if p)


def _clipped_cosine(v1: np.ndarray, v2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 == 0.0 or n2 == 0.0:
        return 0.0
    return float(max(0.0, min(1.0, float(np.dot(v1, v2) / (n1 * n2)))))


def load_benchmark_data() -> Tuple[Dict[str, Dict[str, Any]], Dict[str, str], List[Dict[str, Any]], Dict[str, Any]]:
    with open(DATA_DIR / "dataset" / "jds.json", "r", encoding="utf-8") as f:
        jds_list = json.load(f)
    jds_by_id = {j["job_id"]: j for j in jds_list}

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


def _train_word2vec_vectors(
    tokenized_docs: Sequence[List[str]],
    vector_size: int = 100,
    window: int = 4,
    epochs: int = 12,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], str]:
    """Trains Word2Vec on training-fold tokens using gensim if available, else PyTorch Skip-Gram."""
    try:
        from gensim.models import Word2Vec

        model = Word2Vec(
            sentences=list(tokenized_docs),
            vector_size=vector_size,
            window=window,
            min_count=1,
            workers=1,
            epochs=epochs,
            seed=seed,
        )
        wv = {w: model.wv[w].astype(np.float32) for w in model.wv.index_to_key}
        return wv, "gensim"
    except ImportError:
        import torch
        import torch.nn as nn

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        vocab: Dict[str, int] = {}
        for doc in tokenized_docs:
            for tok in doc:
                if tok not in vocab:
                    vocab[tok] = len(vocab)

        if not vocab:
            return {}, "pytorch_skipgram"

        pairs_c: List[int] = []
        pairs_ctx: List[int] = []
        for doc in tokenized_docs:
            ids = [vocab[t] for t in doc if t in vocab]
            for i, center in enumerate(ids):
                left = max(0, i - window)
                right = min(len(ids), i + window + 1)
                for j in range(left, right):
                    if j != i:
                        pairs_c.append(center)
                        pairs_ctx.append(ids[j])

        if not pairs_c:
            return {w: rng.normal(0, 0.1, vector_size).astype(np.float32) for w in vocab}, "pytorch_skipgram"

        centers_t = torch.tensor(pairs_c, dtype=torch.long)
        contexts_t = torch.tensor(pairs_ctx, dtype=torch.long)
        num_vocab = len(vocab)

        in_emb = nn.Embedding(num_vocab, vector_size)
        out_emb = nn.Embedding(num_vocab, vector_size)
        nn.init.uniform_(in_emb.weight, -0.5 / vector_size, 0.5 / vector_size)
        nn.init.zeros_(out_emb.weight)

        opt = torch.optim.Adam(list(in_emb.parameters()) + list(out_emb.parameters()), lr=0.03)
        batch_size = 4096
        n_pairs = len(pairs_c)
        n_neg = 5

        for _ in range(min(epochs, 8)):
            perm = torch.randperm(n_pairs)
            for s in range(0, n_pairs, batch_size):
                idx = perm[s : s + batch_size]
                c = centers_t[idx]
                pos = contexts_t[idx]
                neg = torch.randint(0, num_vocab, (len(idx), n_neg))

                v_c = in_emb(c)  # (B, D)
                v_pos = out_emb(pos)  # (B, D)
                v_neg = out_emb(neg)  # (B, K, D)

                pos_dot = torch.sum(v_c * v_pos, dim=1)
                neg_dot = torch.bmm(v_neg, v_c.unsqueeze(2)).squeeze(2)

                loss = (
                    -torch.nn.functional.logsigmoid(pos_dot).mean()
                    - torch.nn.functional.logsigmoid(-neg_dot).mean()
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

        weights = in_emb.weight.detach().cpu().numpy().astype(np.float32)
        return {w: weights[idx] for w, idx in vocab.items()}, "pytorch_skipgram"


def _doc_avg_vec(tokens: Sequence[str], wv: Dict[str, np.ndarray], dim: int) -> np.ndarray:
    vecs = [wv[t] for t in tokens if t in wv]
    if not vecs:
        return np.zeros(dim, dtype=np.float32)
    return np.mean(vecs, axis=0).astype(np.float32)


def run_baselines(quick: bool = False) -> Dict[str, Any]:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    jds_by_id, resumes_by_id, labels, splits = load_benchmark_data()

    # Preprocess all texts once using NLTK pipeline
    jd_clean_texts = {jid: nlp_preprocessor.clean_text(_jd_to_text(jd)) for jid, jd in jds_by_id.items()}
    res_clean_texts = {rid: nlp_preprocessor.clean_text(txt) for rid, txt in resumes_by_id.items()}

    jd_lemma_tokens = {jid: nlp_preprocessor.preprocess(_jd_to_text(jd)).lemmatized_tokens for jid, jd in jds_by_id.items()}
    res_lemma_tokens = {rid: nlp_preprocessor.preprocess(txt).lemmatized_tokens for rid, txt in resumes_by_id.items()}
    jd_lemma_str = {jid: " ".join(toks) for jid, toks in jd_lemma_tokens.items()}
    res_lemma_str = {rid: " ".join(toks) for rid, toks in res_lemma_tokens.items()}

    fold_keys = ["fold_0"] if quick else sorted(splits["folds"].keys())

    # Pre-load neural encoders cleanly outside timing or measure encoding latency directly
    print("[INFO] Loading neural encoders (bert-base-uncased and all-MiniLM-L6-v2)...", flush=True)
    bert_enc = BertEncoder(model_name="bert-base-uncased", max_length=256)
    from sentence_transformers import SentenceTransformer
    minilm_enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    # Precompute frozen zero-shot embeddings while measuring encoding latency & memory
    neural_cache: Dict[str, Dict[str, Any]] = {}

    for model_key, encode_fn in [
        ("bert_base_uncased", lambda txts: bert_enc.encode(txts, batch_size=32)),
        ("minilm_l6_v2", lambda txts: minilm_enc.encode(txts, batch_size=64, convert_to_numpy=True, normalize_embeddings=True)),
    ]:
        print(f"[INFO] Encoding 500 resumes + 50 JDs with {model_key}...", flush=True)
        tracemalloc.start()
        t0 = time.perf_counter()
        res_ids = sorted(res_clean_texts.keys())
        jd_ids = sorted(jd_clean_texts.keys())
        res_vecs = encode_fn([res_clean_texts[r] for r in res_ids])
        jd_vecs = encode_fn([jd_clean_texts[j] for j in jd_ids])
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        print(f"[INFO] Finished {model_key} in {elapsed:.2f}s ({elapsed/len(res_ids):.4f}s/resume)", flush=True)

        neural_cache[model_key] = {
            "res": {rid: res_vecs[i] for i, rid in enumerate(res_ids)},
            "jd": {jid: jd_vecs[i] for i, jid in enumerate(jd_ids)},
            "latency_sec_per_resume": elapsed / max(len(res_ids), 1),
            "peak_memory_mb": peak_bytes / (1024 * 1024),
        }

    baseline_names = [
        "bm25",
        "tfidf_cosine",
        "word2vec_cosine",
        "bert_base_uncased",
        "minilm_l6_v2",
    ]
    per_model_folds: Dict[str, List[Dict[str, float]]] = {m: [] for m in baseline_names}
    extra_meta: Dict[str, Any] = {}

    for fold_name in fold_keys:
        print(f"[INFO] Evaluating baselines on {fold_name}...", flush=True)
        fold_idx = int(fold_name.split("_")[1])
        train_rows = [r for r in labels if r["fold"] != fold_idx]
        test_rows = [r for r in labels if r["fold"] == fold_idx]

        train_jds = [r["jd_id"] for r in train_rows]
        train_rels = [r["relevance"] for r in train_rows]
        test_jds = [r["jd_id"] for r in test_rows]
        test_rels = [r["relevance"] for r in test_rows]

        # ---- 1. BM25 (rank-bm25) ----
        tracemalloc.start()
        t0 = time.perf_counter()
        bm25_train_corpus = [res_lemma_tokens[r["resume_id"]] for r in train_rows]
        bm25_test_corpus = [res_lemma_tokens[r["resume_id"]] for r in test_rows]
        bm25_train_idx = BM25Okapi(bm25_train_corpus)
        bm25_test_idx = BM25Okapi(bm25_test_corpus)

        train_pos_map = {r["resume_id"]: i for i, r in enumerate(train_rows)}
        test_pos_map = {r["resume_id"]: i for i, r in enumerate(test_rows)}

        bm25_train_scores_cache = {jid: bm25_train_idx.get_scores(jd_lemma_tokens[jid]) for jid in set(train_jds)}
        bm25_test_scores_cache = {jid: bm25_test_idx.get_scores(jd_lemma_tokens[jid]) for jid in set(test_jds)}

        bm25_train_scores = [float(bm25_train_scores_cache[r["jd_id"]][train_pos_map[r["resume_id"]]]) for r in train_rows]
        bm25_test_scores = [float(bm25_test_scores_cache[r["jd_id"]][test_pos_map[r["resume_id"]]]) for r in test_rows]
        bm25_elapsed = time.perf_counter() - t0
        _, bm25_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        thr = tune_threshold_on_train(bm25_train_scores, train_rels)
        m_bm25 = {
            **compute_ranking_metrics(test_jds, bm25_test_scores, test_rels),
            **compute_classification_metrics(bm25_test_scores, test_rels, thr),
            "latency_sec_per_resume": bm25_elapsed / max(len(test_rows), 1),
            "peak_memory_mb": bm25_peak / (1024 * 1024),
        }
        per_model_folds["bm25"].append(m_bm25)

        # ---- 2. TF-IDF + cosine (sklearn, fit strictly on train fold) ----
        tracemalloc.start()
        t0 = time.perf_counter()
        train_corpus_strs = [res_lemma_str[r["resume_id"]] for r in train_rows] + [
            jd_lemma_str[jid] for jid in set(train_jds)
        ]
        vec_tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        vec_tfidf.fit(train_corpus_strs)

        tf_res_train = vec_tfidf.transform([res_lemma_str[r["resume_id"]] for r in train_rows])
        tf_jd_train = vec_tfidf.transform([jd_lemma_str[r["jd_id"]] for r in train_rows])
        tfidf_train_scores = np.asarray(tf_res_train.multiply(tf_jd_train).sum(axis=1)).ravel().tolist()

        tf_res_test = vec_tfidf.transform([res_lemma_str[r["resume_id"]] for r in test_rows])
        tf_jd_test = vec_tfidf.transform([jd_lemma_str[r["jd_id"]] for r in test_rows])
        tfidf_test_scores = np.asarray(tf_res_test.multiply(tf_jd_test).sum(axis=1)).ravel().tolist()

        tfidf_elapsed = time.perf_counter() - t0
        _, tfidf_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        thr = tune_threshold_on_train(tfidf_train_scores, train_rels)
        m_tfidf = {
            **compute_ranking_metrics(test_jds, tfidf_test_scores, test_rels),
            **compute_classification_metrics(tfidf_test_scores, test_rels, thr),
            "latency_sec_per_resume": tfidf_elapsed / max(len(test_rows), 1),
            "peak_memory_mb": tfidf_peak / (1024 * 1024),
        }
        per_model_folds["tfidf_cosine"].append(m_tfidf)

        # ---- 3. Word2Vec averaged embeddings + cosine (trained strictly on train fold) ----
        tracemalloc.start()
        t0 = time.perf_counter()
        w2v_train_docs = [res_lemma_tokens[r["resume_id"]] for r in train_rows] + [
            jd_lemma_tokens[jid] for jid in set(train_jds)
        ]
        wv, w2v_backend = _train_word2vec_vectors(w2v_train_docs, vector_size=100, epochs=12, seed=42 + fold_idx)
        extra_meta["word2vec_backend"] = w2v_backend

        w2v_train_scores = [
            _clipped_cosine(
                _doc_avg_vec(res_lemma_tokens[r["resume_id"]], wv, 100),
                _doc_avg_vec(jd_lemma_tokens[r["jd_id"]], wv, 100),
            )
            for r in train_rows
        ]
        w2v_test_scores = [
            _clipped_cosine(
                _doc_avg_vec(res_lemma_tokens[r["resume_id"]], wv, 100),
                _doc_avg_vec(jd_lemma_tokens[r["jd_id"]], wv, 100),
            )
            for r in test_rows
        ]
        w2v_elapsed = time.perf_counter() - t0
        _, w2v_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        thr = tune_threshold_on_train(w2v_train_scores, train_rels)
        m_w2v = {
            **compute_ranking_metrics(test_jds, w2v_test_scores, test_rels),
            **compute_classification_metrics(w2v_test_scores, test_rels, thr),
            "latency_sec_per_resume": w2v_elapsed / max(len(test_rows), 1),
            "peak_memory_mb": w2v_peak / (1024 * 1024),
        }
        per_model_folds["word2vec_cosine"].append(m_w2v)

        # ---- 4 & 5. Zero-shot BERT & MiniLM ----
        for model_key in ("bert_base_uncased", "minilm_l6_v2"):
            cache = neural_cache[model_key]
            t0 = time.perf_counter()
            tr_scores = [
                _clipped_cosine(cache["res"][r["resume_id"]], cache["jd"][r["jd_id"]])
                for r in train_rows
            ]
            te_scores = [
                _clipped_cosine(cache["res"][r["resume_id"]], cache["jd"][r["jd_id"]])
                for r in test_rows
            ]
            score_elapsed = time.perf_counter() - t0
            thr = tune_threshold_on_train(tr_scores, train_rels)
            m_neural = {
                **compute_ranking_metrics(test_jds, te_scores, test_rels),
                **compute_classification_metrics(te_scores, test_rels, thr),
                "latency_sec_per_resume": cache["latency_sec_per_resume"] + (score_elapsed / max(len(test_rows), 1)),
                "peak_memory_mb": cache["peak_memory_mb"],
            }
            per_model_folds[model_key].append(m_neural)

    summary = {
        "protocol": "5-fold GroupKFold by jd_id" if not quick else "fold_0 quick smoke check",
        "dataset": "500 resumes x 50 JDs (relevance >= 1 positive for F1)",
        "metadata": extra_meta,
        "models": {},
    }
    for name in baseline_names:
        summary["models"][name] = {
            "aggregated": aggregate_fold_metrics(per_model_folds[name]),
            "folds": per_model_folds[name],
        }

    with open(RESULTS_DIR / "baselines.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    csv_fields = [
        "model",
        "map_mean", "map_std",
        "ndcg_10_mean", "ndcg_10_std",
        "p_at_1_mean", "p_at_3_mean", "p_at_5_mean",
        "precision_mean", "recall_mean", "f1_mean", "f1_std", "accuracy_mean",
        "latency_sec_per_resume", "peak_memory_mb",
    ]
    with open(RESULTS_DIR / "baselines.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()
        for name in baseline_names:
            agg = summary["models"][name]["aggregated"]
            writer.writerow({
                "model": name,
                "map_mean": agg["map"]["mean"],
                "map_std": agg["map"]["std"],
                "ndcg_10_mean": agg["ndcg_10"]["mean"],
                "ndcg_10_std": agg["ndcg_10"]["std"],
                "p_at_1_mean": agg["p_at_1"]["mean"],
                "p_at_3_mean": agg["p_at_3"]["mean"],
                "p_at_5_mean": agg["p_at_5"]["mean"],
                "precision_mean": agg["precision"]["mean"],
                "recall_mean": agg["recall"]["mean"],
                "f1_mean": agg["f1"]["mean"],
                "f1_std": agg["f1"]["std"],
                "accuracy_mean": agg["accuracy"]["mean"],
                "latency_sec_per_resume": agg["latency_sec_per_resume"]["mean"],
                "peak_memory_mb": agg["peak_memory_mb"]["mean"],
            })

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Phase 4 baseline evaluations.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--quick", action="store_true", help="Run fold 0 only for quick smoke testing.")
    group.add_argument("--full", action="store_true", help="Run full 5-fold GroupKFold evaluation.")
    args = parser.parse_args()

    res = run_baselines(quick=args.quick)
    print("\n=== BASELINE RESULTS SUMMARY ===")
    for model_name, payload in res["models"].items():
        agg = payload["aggregated"]
        print(
            f"{model_name:20s} | MAP={agg['map']['mean']:.3f}±{agg['map']['std']:.3f} | "
            f"nDCG@10={agg['ndcg_10']['mean']:.3f} | P@1={agg['p_at_1']['mean']:.3f} | "
            f"P@3={agg['p_at_3']['mean']:.3f} | F1={agg['f1']['mean']:.3f}±{agg['f1']['std']:.3f} | "
            f"Acc={agg['accuracy']['mean']:.3f} | {agg['latency_sec_per_resume']['mean']:.4f}s/res"
        )
