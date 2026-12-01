"""Setup script to download required NLTK corpora for offline NLP preprocessing."""

import sys
import nltk

REQUIRED_CORPORA = [
    ("corpora/stopwords", "stopwords"),
    ("tokenizers/punkt", "punkt"),
    ("tokenizers/punkt_tab", "punkt_tab"),
    ("corpora/wordnet", "wordnet"),
]


def download_nltk_data() -> int:
    """Download missing NLTK resources required by preprocessing and baselines."""
    failures = 0
    for resource_path, package_name in REQUIRED_CORPORA:
        try:
            nltk.data.find(resource_path)
            print(f"[OK] NLTK resource '{package_name}' already present.")
        except LookupError:
            print(f"[INFO] Downloading NLTK resource '{package_name}'...")
            ok = nltk.download(package_name, quiet=False)
            if not ok:
                print(f"[ERROR] Failed to download '{package_name}'.", file=sys.stderr)
                failures += 1
    return failures


if __name__ == "__main__":
    exit_code = download_nltk_data()
    sys.exit(1 if exit_code > 0 else 0)
