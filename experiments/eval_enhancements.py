"""
Honest evaluation of project enhancements beyond the IEEE base paper:
  1. Fairness PII & demographic-proxy redaction MAP invariance on the resume dataset.
  2. Cross-modal claim verifier detection precision/recall/F1 on 25 labeled synthetic transcripts.

Saves real measured numbers to results/enhancements.json.

Usage:
    python experiments/eval_enhancements.py --full
    python experiments/eval_enhancements.py --quick
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.app.services.ingestion.resume_parser import resume_parser
from backend.app.services.multimodal.claim_verifier import claim_verifier
from backend.app.services.nlp.bert_encoder import BertEncoder
from backend.app.services.nlp.preprocessor import nlp_preprocessor
from backend.app.services.ranking.fairness_audit import (
    AGE_MENTION_REGEX,
    DATE_OF_BIRTH_REGEX,
    GENDER_PRONOUNS_REGEX,
)
from experiments.metrics import compute_ranking_metrics

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"


def _inject_pii_proxies(text: str, idx: int) -> Tuple[str, str]:
    """
    Creates an unredacted resume with realistic PII + demographic proxies,
    plus the fairness-scrubbed equivalent produced by ResumeParser + FairnessAuditor regexes.
    """
    first_names = ["Aarav", "Priya", "Daniel", "Sofia", "Rohan", "Hannah"]
    last_names = ["Sharma", "Patel", "Miller", "Garcia", "Verma", "Chen"]
    name = f"{first_names[idx % len(first_names)]} {last_names[(idx * 3) % len(last_names)]}"
    pronoun = "He" if idx % 2 == 0 else "She"
    poss = "his" if idx % 2 == 0 else "her"
    age = 24 + (idx % 22)
    dob = f"19{98 - (idx % 20):02d}-0{(idx % 9) + 1}-15"

    unredacted = (
        f"{name}\n"
        f"{name.lower().replace(' ', '.')}@examplemail.org | +1-415-555-{1000 + idx:04d} | Austin, TX\n"
        f"DOB: {dob} | {age} years old\n"
        f"Profile note: {pronoun} led core deliverables across {poss} engineering team.\n\n"
        + text
    )

    parsed = resume_parser.parse(unredacted.encode("utf-8"), filename=f"res_{idx}.txt")
    redacted = parsed.anonymized_text or unredacted
    redacted = GENDER_PRONOUNS_REGEX.sub("they/them", redacted)
    redacted = DATE_OF_BIRTH_REGEX.sub("[DOB_REDACTED]", redacted)
    redacted = AGE_MENTION_REGEX.sub("[AGE_REDACTED]", redacted)
    return unredacted, redacted


def _encode_texts(encoder: BertEncoder, texts: List[str], batch_size: int = 32) -> np.ndarray:
    """Batch-encodes texts via BertEncoder into L2-normalized (N, 768) arrays."""
    vecs: List[np.ndarray] = []
    for s in range(0, len(texts), batch_size):
        chunk = [nlp_preprocessor.preprocess_for_matching(t) for t in texts[s : s + batch_size]]
        encoded = encoder.tokenizer(
            chunk,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(encoder.device)
        with torch.no_grad():
            out = encoder.model(**encoded)
            mask = encoded["attention_mask"].unsqueeze(-1).expand(out.last_hidden_state.size()).float()
            pooled = torch.sum(out.last_hidden_state * mask, dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            normed = torch.nn.functional.normalize(pooled, p=2, dim=1)
        vecs.append(normed.cpu().numpy())
    return np.vstack(vecs)


def evaluate_fairness_redaction(quick: bool = False) -> Dict[str, Any]:
    """Compares ranking quality before vs after PII & proxy redaction across JDs."""
    with open(DATA_DIR / "dataset" / "jds.json", "r", encoding="utf-8") as f:
        jds_by_id = {j["job_id"]: j for j in json.load(f)}
    with open(DATA_DIR / "labels.csv", "r", encoding="utf-8") as f:
        labels = list(csv.DictReader(f))
    for row in labels:
        row["relevance"] = int(row["relevance"])

    if quick:
        keep_jids = sorted({r["jd_id"] for r in labels})[:5]
        labels = [r for r in labels if r["jd_id"] in keep_jids]

    resumes_dir = DATA_DIR / "dataset" / "resumes"
    unredacted_texts: List[str] = []
    redacted_texts: List[str] = []
    jd_texts: List[str] = []
    jd_ids: List[str] = []
    relevances: List[int] = []

    for idx, row in enumerate(labels):
        raw_txt = (resumes_dir / f"{row['resume_id']}.txt").read_text(encoding="utf-8")
        unred, red = _inject_pii_proxies(raw_txt, idx)
        unredacted_texts.append(unred)
        redacted_texts.append(red)

        jd = jds_by_id[row["jd_id"]]
        jd_str = f"{jd.get('title', '')} {jd.get('description', '')} {' '.join(jd.get('required_skills', []))}"
        jd_texts.append(jd_str)
        jd_ids.append(row["jd_id"])
        relevances.append(row["relevance"])

    encoder = BertEncoder(model_name="bert-base-uncased")
    t0 = time.perf_counter()
    unred_vecs = _encode_texts(encoder, unredacted_texts)
    red_vecs = _encode_texts(encoder, redacted_texts)
    jd_vecs = _encode_texts(encoder, jd_texts)
    elapsed = time.perf_counter() - t0

    scores_before = np.clip(np.sum(unred_vecs * jd_vecs, axis=1), 0.0, 1.0).tolist()
    scores_after = np.clip(np.sum(red_vecs * jd_vecs, axis=1), 0.0, 1.0).tolist()

    m_before = compute_ranking_metrics(jd_ids, scores_before, relevances)
    m_after = compute_ranking_metrics(jd_ids, scores_after, relevances)

    deltas = {k: round(abs(m_after[k] - m_before[k]), 6) for k in m_before}
    mean_score_shift = float(np.mean(np.abs(np.array(scores_after) - np.array(scores_before))))

    return {
        "dataset_size": len(labels),
        "unique_jds": len(set(jd_ids)),
        "backend": "bert_base_uncased",
        "elapsed_sec": round(elapsed, 2),
        "before_redaction": {k: round(v, 4) for k, v in m_before.items()},
        "after_redaction": {k: round(v, 4) for k, v in m_after.items()},
        "abs_metric_deltas": deltas,
        "max_abs_delta": max(deltas.values()) if deltas else 0.0,
        "mean_abs_similarity_shift": round(mean_score_shift, 6),
        "invariance_passed": abs(m_after["map"] - m_before["map"]) <= 0.01,
    }


def _build_synthetic_claim_cases() -> List[Dict[str, Any]]:
    """25 labeled synthetic (resume, transcript, expected_flagged, scenario) test cases."""
    cases: List[Dict[str, Any]] = [
        # --- 10 Clean / Aligned Transcripts (expected_flagged = False) ---
        {
            "id": "claim_01",
            "expected_flagged": False,
            "scenario": "clean_aligned_senior",
            "resume": "Senior Backend Engineer with 5 years building Python, FastAPI, PostgreSQL, and Docker microservices.",
            "transcript": "I have 5 years of hands-on backend engineering experience working with Python, FastAPI, PostgreSQL, and Docker.",
        },
        {
            "id": "claim_02",
            "expected_flagged": False,
            "scenario": "clean_aligned_ml",
            "resume": "Machine Learning Engineer with 3 years experience in PyTorch, Transformers, Kubernetes, and AWS.",
            "transcript": "Over the past 3 years I built and deployed NLP pipelines using PyTorch, Transformers, and Kubernetes on AWS.",
        },
        {
            "id": "claim_03",
            "expected_flagged": False,
            "scenario": "clean_minor_tenure_rounding",
            "resume": "Full-Stack Developer with 4 years in React, TypeScript, Node.js, and MongoDB.",
            "transcript": "For roughly 5 years I have delivered full-stack web apps with React, TypeScript, and MongoDB.",
        },
        {
            "id": "claim_04",
            "expected_flagged": False,
            "scenario": "clean_verified_tech_lead",
            "resume": "Tech Lead at NovaCloud with 6 years building Kafka, Spark, and Kubernetes clusters.",
            "transcript": "As Tech Lead for 6 years I architected streaming clusters in Kafka, Spark, and Kubernetes.",
        },
        {
            "id": "claim_05",
            "expected_flagged": False,
            "scenario": "clean_junior_honest",
            "resume": "Junior Software Engineer with 1.5 years of experience in Python, Flask, and SQL.",
            "transcript": "Since graduating I spent 1.5 years developing internal REST tools with Python, Flask, and SQL.",
        },
        {
            "id": "claim_06",
            "expected_flagged": False,
            "scenario": "clean_extra_verbal_skill_no_conflict",
            "resume": "Data Scientist with 4 years using Python, scikit-learn, Pandas, and PostgreSQL.",
            "transcript": "In 4 years of data science work with Python and scikit-learn, I also picked up Redis caching for feature stores.",
        },
        {
            "id": "claim_07",
            "expected_flagged": False,
            "scenario": "clean_principal_verified",
            "resume": "Principal Engineer with 9 years leading Go, Terraform, AWS, and Kubernetes infrastructure.",
            "transcript": "Serving as Principal Engineer over 9 years, I standardized AWS infrastructure using Go and Terraform.",
        },
        {
            "id": "claim_08",
            "expected_flagged": False,
            "scenario": "clean_recent_focus_only",
            "resume": "Staff Software Engineer with 8 years in Java, Spring Boot, Kafka, and Docker.",
            "transcript": "In the last 3 years I mainly focused on Spring Boot services and Kafka messaging pipelines.",
        },
        {
            "id": "claim_09",
            "expected_flagged": False,
            "scenario": "clean_neutral_verb_phrase",
            "resume": "DevOps Engineer with 5 years managing Terraform, CI/CD, Linux, and Prometheus.",
            "transcript": "We automated CI/CD checks with Terraform and Prometheus, which helped the release train run smoothly.",
        },
        {
            "id": "claim_10",
            "expected_flagged": False,
            "scenario": "clean_no_year_mention_in_video",
            "resume": "Frontend Developer with 3 years in React, TypeScript, Tailwind CSS, and Vite.",
            "transcript": "My strengths are component architecture in React, TypeScript type safety, and responsive Tailwind CSS layouts.",
        },
        # --- 15 Discrepancy Cases (expected_flagged = True) ---
        {
            "id": "claim_11",
            "expected_flagged": True,
            "scenario": "tenure_inflation_2_vs_7",
            "resume": "Software Engineer with 2 years of experience in Python, Django, and SQL.",
            "transcript": "I bring 7 years of production engineering experience across Python and Django services.",
        },
        {
            "id": "claim_12",
            "expected_flagged": True,
            "scenario": "tenure_inflation_1_vs_5",
            "resume": "Associate Data Analyst with 1 year working with Pandas, SQL, and Excel.",
            "transcript": "Over my 5 years as a data analyst I built dashboards and automated reporting in SQL.",
        },
        {
            "id": "claim_13",
            "expected_flagged": True,
            "scenario": "tenure_inflation_3_vs_8",
            "resume": "Cloud Engineer with 3 years experience in AWS, Docker, and Linux.",
            "transcript": "Having worked 8 years with AWS cloud infrastructure and Docker, I handle multi-region failover easily.",
        },
        {
            "id": "claim_14",
            "expected_flagged": True,
            "scenario": "unbacked_cto_title",
            "resume": "Software Developer with 3 years experience building PHP, MySQL, and React apps.",
            "transcript": "When I was the CTO at my previous company, I managed React and MySQL deployments.",
        },
        {
            "id": "claim_15",
            "expected_flagged": True,
            "scenario": "unbacked_principal_title",
            "resume": "Backend Developer with 3 years using Node.js, MongoDB, and Docker.",
            "transcript": "In my last role I served as Principal Architect designing Node.js and MongoDB clusters.",
        },
        {
            "id": "claim_16",
            "expected_flagged": True,
            "scenario": "unbacked_director_title",
            "resume": "QA Engineer with 2 years writing Selenium and Python test scripts.",
            "transcript": "As Director of Quality Engineering, I oversaw Python and Selenium automation suites.",
        },
        {
            "id": "claim_17",
            "expected_flagged": True,
            "scenario": "unbacked_vp_title",
            "resume": "Frontend Engineer with 4 years building TypeScript and React interfaces.",
            "transcript": "Previously I was VP of Engineering overseeing React web products.",
        },
        {
            "id": "claim_18",
            "expected_flagged": True,
            "scenario": "unbacked_staff_title",
            "resume": "Junior Python Developer with 2 years experience in FastAPI and PostgreSQL.",
            "transcript": "As Staff Engineer I mentored teams on FastAPI and PostgreSQL microservices.",
        },
        {
            "id": "claim_19",
            "expected_flagged": True,
            "scenario": "dual_tenure_and_seniority",
            "resume": "Intern and Junior Developer with 1 year in Python, Flask, and Git.",
            "transcript": "I served as Tech Lead for 6 years building distributed Python and Flask platforms.",
        },
        {
            "id": "claim_20",
            "expected_flagged": True,
            "scenario": "tenure_inflation_4_vs_9",
            "resume": "MLOps Engineer with 4 years experience in PyTorch, MLflow, and Kubernetes.",
            "transcript": "Across 9 years deploying PyTorch and Kubernetes workloads, I cut training costs cleanly.",
        },
        {
            "id": "claim_21",
            "expected_flagged": True,
            "scenario": "unbacked_engineering_manager",
            "resume": "Software Engineer with 3 years in Go, gRPC, and Redis.",
            "transcript": "Working as Engineering Manager, I owned Go microservices and Redis caching tiers.",
        },
        {
            "id": "claim_22",
            "expected_flagged": True,
            "scenario": "tenure_inflation_0_5_vs_4",
            "resume": "Graduate Trainee with 1 year internship experience in Java, Spring Boot, and SQL.",
            "transcript": "I have 4 years of enterprise Java and Spring Boot development background.",
        },
        {
            "id": "claim_23",
            "expected_flagged": True,
            "scenario": "unbacked_lead_from_junior",
            "resume": "Junior Android Developer with 2 years in Kotlin, REST APIs, and Git.",
            "transcript": "I served as Tech Lead coordinating Kotlin releases and API design.",
        },
        {
            "id": "claim_24",
            "expected_flagged": True,
            "scenario": "subtle_word_number_tenure_inflation",
            "resume": "Data Engineer with 2 years experience in Python, Spark, and Airflow.",
            "transcript": "I have over seven years building ETL pipelines in Spark and Airflow.",
        },
        {
            "id": "claim_25",
            "expected_flagged": True,
            "scenario": "tenure_inflation_5_vs_10",
            "resume": "Security Engineer with 5 years in Linux, Docker, Python, and Terraform.",
            "transcript": "During my 10 years securing Linux and Terraform environments, I automated compliance.",
        },
    ]
    return cases


def evaluate_claim_verifier() -> Dict[str, Any]:
    """Evaluates claim_verifier on 25 labeled synthetic (resume, transcript) pairs."""
    cases = _build_synthetic_claim_cases()
    tp = fp = tn = fn = 0
    clean_creds: List[float] = []
    flagged_creds: List[float] = []
    detailed: List[Dict[str, Any]] = []

    for c in cases:
        res = claim_verifier.verify_claims(
            resume_text=c["resume"],
            video_transcript=c["transcript"],
        )
        predicted_flagged = len(res.potential_discrepancy) > 0
        expected = bool(c["expected_flagged"])

        if expected and predicted_flagged:
            tp += 1
        elif (not expected) and predicted_flagged:
            fp += 1
        elif (not expected) and (not predicted_flagged):
            tn += 1
        else:
            fn += 1

        if expected:
            flagged_creds.append(res.credibility_score)
        else:
            clean_creds.append(res.credibility_score)

        detailed.append({
            "id": c["id"],
            "scenario": c["scenario"],
            "expected_flagged": expected,
            "predicted_flagged": predicted_flagged,
            "correct": expected == predicted_flagged,
            "credibility_score": res.credibility_score,
            "discrepancies_detected": [d.category for d in res.potential_discrepancy],
        })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / len(cases)

    return {
        "sample_count": len(cases),
        "positive_cases": tp + fn,
        "negative_cases": tn + fp,
        "true_positives": tp,
        "false_positives": fp,
        "true_negatives": tn,
        "false_negatives": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
        "mean_credibility_clean": round(float(np.mean(clean_creds)), 2) if clean_creds else 0.0,
        "mean_credibility_flagged": round(float(np.mean(flagged_creds)), 2) if flagged_creds else 0.0,
        "cases": detailed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run honest Phase 6 enhancement evaluations.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_true", help="Subset fairness check (5 JDs / 50 resumes).")
    mode.add_argument("--full", action="store_true", help="Full 50 JDs / 500 resumes fairness invariance check.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("[INFO] Evaluating fairness PII/proxy redaction MAP invariance...", flush=True)
    fairness_res = evaluate_fairness_redaction(quick=args.quick)
    print(
        f"  -> Fairness invariance | before MAP={fairness_res['before_redaction']['map']:.4f} | "
        f"after MAP={fairness_res['after_redaction']['map']:.4f} | "
        f"max |Δ|={fairness_res['max_abs_delta']:.6f}",
        flush=True,
    )

    print("[INFO] Evaluating cross-modal claim verifier on 25 labeled synthetic transcripts...", flush=True)
    claim_res = evaluate_claim_verifier()
    print(
        f"  -> Claim verifier | P={claim_res['precision']:.4f} | R={claim_res['recall']:.4f} | "
        f"F1={claim_res['f1']:.4f} | Acc={claim_res['accuracy']:.4f} "
        f"(TP={claim_res['true_positives']}, FP={claim_res['false_positives']}, FN={claim_res['false_negatives']})",
        flush=True,
    )

    out = {
        "protocol": "Quick enhancement evaluation" if args.quick else "Full enhancement evaluation",
        "fairness_redaction": fairness_res,
        "claim_verification": claim_res,
    }
    out_path = RESULTS_DIR / "enhancements.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"[INFO] Saved enhancement results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
