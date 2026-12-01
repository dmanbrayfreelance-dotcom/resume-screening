"""
Measures end-to-end single-resume screening inference latency (preprocess + embed + score)
and peak traced memory across all supported backends:
  - bm25
  - tfidf
  - bert (zero-shot bert-base-uncased)
  - minilm (sentence-transformers/all-MiniLM-L6-v2)
  - finetuned (multiview field extractor + bert-base-uncased + HierarchicalFieldAggregator)

Saves real measurements to results/latency.json.

Usage:
    python experiments/benchmark_latency.py --full
    python experiments/benchmark_latency.py --quick
"""

import argparse
import csv
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.core.config import settings
from backend.app.services.nlp.bert_encoder import BertEncoder
from backend.app.services.nlp.multiview import MultiviewEmbeddingService
from backend.app.services.nlp.preprocessor import nlp_preprocessor

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


def _load_sample_pairs(n: int) -> List[Dict[str, Any]]:
    with open(DATA_DIR / "dataset" / "jds.json", "r", encoding="utf-8") as f:
        jds_by_id = {j["job_id"]: j for j in json.load(f)}
    with open(DATA_DIR / "labels.csv", "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))[:n]
    resumes_dir = DATA_DIR / "dataset" / "resumes"
    pairs = []
    for row in rows:
        jd = jds_by_id[row["jd_id"]]
        jd_text = f"{jd.get('title', '')} {jd.get('description', '')} {' '.join(jd.get('required_skills', []))}"
        res_text = (resumes_dir / f"{row['resume_id']}.txt").read_text(encoding="utf-8")
        pairs.append({"jd": jd, "jd_text": jd_text, "resume_text": res_text})
    return pairs


def _time_per_resume(fn, items: List[Any], warmup: int = 1) -> Dict[str, Any]:
    for item in items[:warmup]:
        fn(item)

    latencies: List[float] = []
    tracemalloc.start()
    t_total0 = time.perf_counter()
    for item in items:
        t0 = time.perf_counter()
        fn(item)
        latencies.append(time.perf_counter() - t0)
    total_sec = time.perf_counter() - t_total0
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "sec_per_resume": round(float(np.mean(latencies)), 4),
        "std_sec": round(float(np.std(latencies)), 4),
        "total_sec": round(float(total_sec), 4),
        "peak_memory_mb": round(float(peak_bytes / (1024 * 1024)), 2),
        "samples": len(items),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark inference latency across backends.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Benchmark on 5 sample resumes.")
    mode.add_argument("--full", action="store_true", help="Benchmark on 20 sample resumes.")
    args = parser.parse_args()

    n_samples = 5 if args.quick else 20
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pairs = _load_sample_pairs(n_samples)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Any] = {}

    # 1. BM25 (tokenize resume + score against JD tokens within small corpus)
    corpus_tokens = [nlp_preprocessor.preprocess_for_matching(p["resume_text"]).split() for p in pairs]
    bm25 = BM25Okapi(corpus_tokens)

    def _run_bm25(pair: Dict[str, Any]) -> float:
        _ = nlp_preprocessor.preprocess_for_matching(pair["resume_text"]).split()
        q = nlp_preprocessor.preprocess_for_matching(pair["jd_text"]).split()
        scores = bm25.get_scores(q)
        return float(scores[0]) if len(scores) else 0.0

    results["bm25"] = {**_time_per_resume(_run_bm25, pairs), "device": "cpu", "status": "ok"}

    # 2. TF-IDF + cosine
    tfidf_vec = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    tfidf_vec.fit([nlp_preprocessor.preprocess_for_matching(p["resume_text"]) for p in pairs])

    def _run_tfidf(pair: Dict[str, Any]) -> float:
        r_clean = nlp_preprocessor.preprocess_for_matching(pair["resume_text"])
        j_clean = nlp_preprocessor.preprocess_for_matching(pair["jd_text"])
        mat = tfidf_vec.transform([r_clean, j_clean])
        return float(cosine_similarity(mat[0], mat[1])[0, 0])

    results["tfidf"] = {**_time_per_resume(_run_tfidf, pairs), "device": "cpu", "status": "ok"}

    # 3. Zero-shot BERT
    bert = BertEncoder(model_name="bert-base-uncased")

    def _run_bert(pair: Dict[str, Any]) -> float:
        r_v = bert.encode(nlp_preprocessor.preprocess_for_matching(pair["resume_text"]))
        j_v = bert.encode(nlp_preprocessor.preprocess_for_matching(pair["jd_text"]))
        return float(np.dot(r_v, j_v))

    results["bert"] = {**_time_per_resume(_run_bert, pairs), "device": device, "status": "ok"}

    # 4. MiniLM
    minilm = SentenceTransformer(settings.EMBEDDING_MODEL_NAME)

    def _run_minilm(pair: Dict[str, Any]) -> float:
        r_v = minilm.encode(nlp_preprocessor.preprocess_for_matching(pair["resume_text"]), normalize_embeddings=True)
        j_v = minilm.encode(nlp_preprocessor.preprocess_for_matching(pair["jd_text"]), normalize_embeddings=True)
        return float(np.dot(r_v, j_v))

    results["minilm"] = {**_time_per_resume(_run_minilm, pairs), "device": device, "status": "ok"}

    # 5. Fine-tuned Multiview
    ckpt_path = ROOT_DIR / settings.MULTIVIEW_CHECKPOINT_PATH
    if ckpt_path.exists():
        mv = MultiviewEmbeddingService(str(ckpt_path))

        def _run_mv(pair: Dict[str, Any]) -> float:
            r_v = mv.encode_resume(pair["resume_text"])
            j_v = mv.encode_jd(pair["jd"])
            return float(np.dot(r_v, j_v))

        results["finetuned"] = {**_time_per_resume(_run_mv, pairs), "device": device, "status": "ok"}
    else:
        results["finetuned"] = {
            "sec_per_resume": None,
            "device": device,
            "status": f"checkpoint_missing ({ckpt_path})",
        }

    payload = {
        "protocol": "End-to-end single-resume preprocess + encode + cosine score benchmark (1 warmup)",
        "device": device,
        "num_resumes": n_samples,
        "backends": results,
    }
    out_path = RESULTS_DIR / "latency.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    for bname, info in results.items():
        print(f"  -> {bname:10s} | sec/resume={info.get('sec_per_resume')} | device={info.get('device')} | status={info.get('status')}")
    print(f"[INFO] Saved latency benchmark to {out_path}", flush=True)


if __name__ == "__main__":
    main()
