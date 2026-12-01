import logging
import re
import unicodedata
from typing import List, Set
from pydantic import BaseModel, Field

logger = logging.getLogger("app.services.nlp.preprocessor")

# Protected technical terms that must NOT be aggressively split or stripped
PROTECTED_TECH_TERMS = {
    "c++",
    "c#",
    ".net",
    "asp.net",
    "node.js",
    "next.js",
    "vue.js",
    "react.js",
    "nuxt.js",
    "nest.js",
    "three.js",
    "d3.js",
    "express.js",
    "angular.js",
    "ai/ml",
    "ci/cd",
    "tcp/ip",
    "rest/graphql",
    "pl/sql",
    "t-sql",
    "scikit-learn",
    "power bi",
    "f#",
    "r",
    "go",
    "objective-c",
    "sql/nosql",
    "onnx runtime",
    "hugging face",
}

URL_REGEX = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
EMAIL_STRIP_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")

# Standard English stopwords fallback
DEFAULT_STOPWORDS: Set[str] = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an", "and", "any", "are",
    "aren't", "as", "at", "be", "because", "been", "before", "being", "below", "between", "both",
    "but", "by", "can't", "cannot", "could", "couldn't", "did", "didn't", "do", "does", "doesn't",
    "doing", "don't", "down", "during", "each", "few", "for", "from", "further", "had", "hadn't",
    "has", "hasn't", "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
    "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i", "i'd", "i'll",
    "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's", "its", "itself", "let's",
    "me", "more", "most", "mustn't", "my", "myself", "no", "nor", "not", "of", "off", "on", "once",
    "only", "or", "other", "ought", "our", "ours", "ourselves", "out", "over", "own", "same",
    "shan't", "she", "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
    "than", "that", "that's", "the", "their", "theirs", "them", "themselves", "then", "there",
    "there's", "these", "they", "they'd", "they'll", "they're", "they've", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "wasn't", "we", "we'd",
    "we'll", "we're", "we've", "were", "weren't", "what", "what's", "when", "when's", "where",
    "where's", "which", "while", "who", "who's", "whom", "why", "why's", "with", "won't",
    "would", "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
    "yourself", "yourselves",
}

LEMMA_SUFFIX_RULES = [
    ("sses", "ss"),
    ("ies", "y"),
    ("eed", "ee"),
    ("ed", ""),
    ("ing", ""),
    ("izer", "ize"),
    ("izes", "ize"),
    ("ized", "ize"),
    ("ation", "ate"),
    ("ations", "ate"),
    ("abilities", "ability"),
    ("ities", "ity"),
    ("s", ""),
]


class PreprocessedOutput(BaseModel):
    normalized_text: str
    tokens: List[str]
    filtered_tokens: List[str]
    lemmatized_tokens: List[str]
    preserved_tech_terms: List[str] = Field(default_factory=list)
    preprocessed_text: str = ""


class NLPPreprocessorService:
    """
    Normalizes textual artifacts, strips URLs and noisy special characters,
    tokenizes using NLTK (with protected technical keywords intact), removes stopwords,
    and applies WordNet lemmatization.
    """

    def __init__(self):
        self._stopwords = self._init_stopwords()
        self._lemmatizer = self._init_lemmatizer()
        self._nltk_tokenizer = self._init_tokenizer()

    def _init_stopwords(self) -> Set[str]:
        try:
            from nltk.corpus import stopwords

            words = set(stopwords.words("english"))
            for term in PROTECTED_TECH_TERMS:
                words.discard(term)
                words.discard(term.lower())
            return words
        except Exception as exc:
            logger.warning(f"NLTK stopwords unavailable ({exc}); using default stopword set.")
            return set(DEFAULT_STOPWORDS)

    def _init_lemmatizer(self):
        try:
            from nltk.stem import WordNetLemmatizer

            lemmatizer = WordNetLemmatizer()
            lemmatizer.lemmatize("testing")
            return lemmatizer
        except Exception as exc:
            logger.warning(f"NLTK WordNetLemmatizer unavailable ({exc}); using suffix fallback.")
            return None

    def _init_tokenizer(self):
        try:
            from nltk.tokenize import word_tokenize

            word_tokenize("check nltk punkt")
            return word_tokenize
        except Exception as exc:
            logger.warning(f"NLTK word_tokenize unavailable ({exc}); using regex fallback.")
            return None

    def clean_text(self, text: str, strip_urls: bool = True) -> str:
        """
        Removes URLs, noisy Unicode artifacts, smart quotes, bullet marks, and extraneous symbols
        while normalizing whitespace.
        """
        if not text:
            return ""

        text = unicodedata.normalize("NFKC", text)

        if strip_urls:
            text = URL_REGEX.sub(" ", text)
            text = EMAIL_STRIP_REGEX.sub(" ", text)

        text = text.replace("“", '"').replace("”", '"').replace("‘", "'").replace("’", "'")
        text = text.replace("–", "-").replace("—", "-").replace("…", "...")
        text = re.sub(r"[\u2022\u2023\u25E6\u2043\u2219▪•◆*|_~`^]", " ", text)

        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        return text.strip()

    def tokenize(self, text: str) -> tuple[List[str], List[str]]:
        """
        Extracts tokens via NLTK word_tokenize (or regex fallback) while preserving
        compound technical keywords (C++, .NET, Node.js, CI/CD, etc.).
        """
        if not text:
            return [], []

        cleaned = self.clean_text(text)
        lowered = cleaned.lower()

        preserved_found: List[str] = []
        placeholder_map = {}

        sorted_terms = sorted(PROTECTED_TECH_TERMS, key=len, reverse=True)
        masked_text = lowered
        for i, term in enumerate(sorted_terms):
            pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
            if re.search(pattern, masked_text):
                placeholder = f"PROTECTEDTECH{i}TOKEN"
                placeholder_map[placeholder.lower()] = term
                preserved_found.append(term)
                masked_text = re.sub(pattern, f" {placeholder} ", masked_text)

        if self._nltk_tokenizer is not None:
            try:
                raw_tokens = self._nltk_tokenizer(masked_text)
            except Exception:
                raw_tokens = re.findall(r"[A-Za-z0-9_#+.-]+|\S", masked_text)
        else:
            raw_tokens = re.findall(r"[A-Za-z0-9_#+.-]+|\S", masked_text)

        final_tokens: List[str] = []
        for t in raw_tokens:
            cleaned_t = t.strip(".,;:()[]{}\"'")
            if not cleaned_t:
                continue

            if cleaned_t.lower() in placeholder_map:
                final_tokens.append(placeholder_map[cleaned_t.lower()])
            elif cleaned_t in PROTECTED_TECH_TERMS:
                final_tokens.append(cleaned_t)
            else:
                if re.match(r"^[^\w]+$", cleaned_t) and cleaned_t not in {"c++", "c#"}:
                    continue
                final_tokens.append(cleaned_t)

        return final_tokens, preserved_found

    def filter_stopwords(self, tokens: List[str]) -> List[str]:
        """Filters out non-technical English stopwords."""
        filtered = []
        for token in tokens:
            t_lower = token.lower()
            if t_lower in PROTECTED_TECH_TERMS:
                filtered.append(token)
            elif t_lower not in self._stopwords and len(token) > 1:
                filtered.append(token)
        return filtered

    def lemmatize(self, tokens: List[str]) -> List[str]:
        """Lemmatizes tokens to root form while keeping protected tech terms intact."""
        lemmatized = []
        for token in tokens:
            t_lower = token.lower()
            if t_lower in PROTECTED_TECH_TERMS:
                lemmatized.append(token)
            elif self._lemmatizer is not None:
                try:
                    lemmatized.append(self._lemmatizer.lemmatize(token))
                except Exception:
                    lemmatized.append(self._rule_based_lemma(token))
            else:
                lemmatized.append(self._rule_based_lemma(token))
        return lemmatized

    def _rule_based_lemma(self, word: str) -> str:
        """Deterministic morphological lemmatization fallback."""
        w = word.lower()
        if len(w) <= 3:
            return word
        for suffix, replacement in LEMMA_SUFFIX_RULES:
            if w.endswith(suffix) and len(w) > len(suffix) + 2:
                return w[: -len(suffix)] + replacement
        return word

    def preprocess(self, text: str) -> PreprocessedOutput:
        """Full end-to-end NLTK NLP preprocessing pipeline."""
        normalized = self.clean_text(text)
        tokens, preserved = self.tokenize(normalized)
        filtered = self.filter_stopwords(tokens)
        lemmas = self.lemmatize(filtered)

        return PreprocessedOutput(
            normalized_text=normalized,
            tokens=tokens,
            filtered_tokens=filtered,
            lemmatized_tokens=lemmas,
            preserved_tech_terms=preserved,
            preprocessed_text=" ".join(lemmas),
        )

    def preprocess_for_matching(self, text: str) -> str:
        """Returns cleaned, stopword-removed, lemmatized text ready for embedding/scoring."""
        if not text or not text.strip():
            return ""
        out = self.preprocess(text)
        return out.preprocessed_text or out.normalized_text


nlp_preprocessor = NLPPreprocessorService()
