# Synthetic Benchmark Dataset (`500 Resumes × 50 JDs`)

This directory contains the reproducible, anonymized synthetic dataset built to evaluate both the approved abstract (*500 anonymized resumes and 50 job descriptions*) and the 5-fold GroupKFold ranking protocol from the IEEE base paper (Čeović et al.).

## Generation
Run deterministically with seed `42`:
```bash
python data/generate_dataset.py --seed 42
python data/check_leakage.py
```

## Directory Layout
- `data/dataset/jds.json`: 50 Job Descriptions spanning **8 tech role families** (25 reused from `data/sample_jds/benchmark_25_jds.json` + 25 newly authored roles).
- `data/dataset/resumes/res_0001.txt` .. `res_0500.txt`: 500 anonymized candidate resumes (`CANDIDATE-0001`..`CANDIDATE-0500`, zero real PII).
- `data/dataset/samples/`: Sample `.pdf` and `.docx` resume files generated for multi-format parser verification.
- `data/labels.csv`: Ground-truth labels (`jd_id, resume_id, relevance, role_family, fit_type, fold`).
- `data/splits/group_kfold_5.json`: 5-fold `GroupKFold` splits grouped strictly by `jd_id` (40 train JDs / 10 test JDs per fold).

## Relevance Labels
Each JD is paired with 10 unique resumes:
- **`2` (Strong Fit, 3 per JD = 150 total):** Meets/exceeds required experience and education, and expresses core competencies via **paraphrased semantic phrasing** (testing semantic understanding beyond exact keyword matching).
- **`1` (Partial Fit, 3 per JD = 150 total):** Matches ~40–50% of required skills or comes from an adjacent role with lower tenure.
- **`0` (Not Relevant, 4 per JD = 200 total):**
  - *Keyword-Stuffed Negatives (2 per JD = 100 total):* Non-technical background that appends raw JD keywords in an ungrounded tags section, designed to expose lexical TF-IDF / BM25 vulnerability.
  - *Out-of-Domain Negatives (2 per JD = 100 total):* Legitimate engineering resumes from an unrelated role family.

## Limitations (Synthetic Data)
- Generated via deterministic templates (`seed=42`) rather than scraped real-world CVs to protect candidate privacy and ensure zero PII leakage.
- Vocabulary diversity is narrower than real human-authored resumes; paraphrasing tests controlled semantic synonyms rather than open-ended prose variation.
- Should be interpreted as an offline reproducible benchmark for model comparison, not as a measure of real-world production hiring accuracy.
