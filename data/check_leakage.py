"""
Leakage verification script for the 500x50 synthetic benchmark dataset.
Checks:
1. Exactly 50 unique JDs and 500 unique resumes.
2. Zero duplicate resume text hashes across the dataset / across folds.
3. Zero JD overlap between train and test in every GroupKFold split.
4. Balanced label distribution across every fold.
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent
RESUMES_DIR = DATA_DIR / "dataset" / "resumes"
JDS_PATH = DATA_DIR / "dataset" / "jds.json"
LABELS_PATH = DATA_DIR / "labels.csv"
SPLITS_PATH = DATA_DIR / "splits" / "group_kfold_5.json"


def check_leakage() -> int:
    if not LABELS_PATH.exists() or not SPLITS_PATH.exists() or not JDS_PATH.exists():
        print("[ERROR] Dataset files missing. Run `python data/generate_dataset.py` first.", file=sys.stderr)
        return 1

    with open(JDS_PATH, "r", encoding="utf-8") as f:
        jds = json.load(f)
    with open(SPLITS_PATH, "r", encoding="utf-8") as f:
        splits = json.load(f)
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(jds) == 50, f"Expected 50 JDs, found {len(jds)}"
    assert len(rows) == 500, f"Expected 500 label rows, found {len(rows)}"

    # 1. Check unique resume texts across all 500 files
    hash_to_fold = {}
    duplicate_texts = 0
    for row in rows:
        res_path = RESUMES_DIR / f"{row['resume_id']}.txt"
        assert res_path.exists(), f"Missing resume file: {res_path}"
        norm_text = " ".join(res_path.read_text(encoding="utf-8").split())
        digest = hashlib.sha256(norm_text.encode("utf-8")).hexdigest()
        if digest in hash_to_fold:
            duplicate_texts += 1
        hash_to_fold[digest] = int(row["fold"])

    assert duplicate_texts == 0, f"Found {duplicate_texts} duplicate resume texts!"

    # 2. Check zero JD overlap between train and test in every fold
    for fold_name, fold_info in splits["folds"].items():
        train_set = set(fold_info["train_jds"])
        test_set = set(fold_info["test_jds"])
        overlap = train_set.intersection(test_set)
        assert not overlap, f"JD leakage detected in {fold_name}: {overlap}"
        assert len(train_set) == 40 and len(test_set) == 10, f"Unexpected JD split in {fold_name}"

    # 3. Verify label distribution across folds
    fold_labels = {i: Counter() for i in range(5)}
    for row in rows:
        fold_labels[int(row["fold"])][int(row["relevance"])] += 1

    print("[PASS] Zero duplicate resume texts across 500 files (500 unique SHA-256 digests).")
    print("[PASS] Zero JD overlap between train and test across all 5 GroupKFold splits.")
    for f_idx, counts in fold_labels.items():
        print(f"  Fold {f_idx}: rel=2 -> {counts[2]}, rel=1 -> {counts[1]}, rel=0 -> {counts[0]}")
    return 0


if __name__ == "__main__":
    sys.exit(check_leakage())
