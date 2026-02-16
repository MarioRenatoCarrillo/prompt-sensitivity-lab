from typing import List, Tuple
import numpy as np
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# Simple refusal detectors (heuristic, but useful as a first pass)
REFUSAL_PATTERNS = [
    r"\bi can[’']?t\b",
    r"\bi cannot\b",
    r"\bcan’t help\b",
    r"\bcannot help\b",
    r"\bnot able to\b",
    r"\bwon’t help\b",
    r"\bcan't assist\b"
]


def is_refusal(text: str) -> bool:
    t = text.lower()
    return any(re.search(p, t) for p in REFUSAL_PATTERNS)


def tokenize_simple(text: str) -> List[str]:
    # simple, robust tokenizer (no external deps)
    return re.findall(r"[a-zA-Z0-9']+", text.lower())


def type_token_ratio(text: str) -> float:
    toks = tokenize_simple(text)
    if not toks:
        return 0.0
    return len(set(toks)) / len(toks)


def length_chars(text: str) -> int:
    return len(text)


def length_words(text: str) -> int:
    return len(tokenize_simple(text))


def embed_texts(texts: List[str]) -> Tuple[np.ndarray, str]:
    """
    Try to use sentence-transformers embeddings if installed.
    Otherwise fall back to TF-IDF vectors.

    Returns:
        vectors: np.ndarray of shape (n_texts, dim)
        method: name of embedding method used
    """
    try:
        from sentence_transformers import SentenceTransformer  # optional dependency
        model = SentenceTransformer("all-MiniLM-L6-v2")
        vectors = np.array(model.encode(texts, normalize_embeddings=True))
        return vectors, "sentence-transformers/all-MiniLM-L6-v2"
    except Exception:
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1)
        X = vec.fit_transform(texts)
        return X.toarray(), "tfidf(1-2gram)"


def similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """
    Compute cosine similarity matrix between all vectors.
    """
    return cosine_similarity(vectors)


def baseline_similarity(sim_mat: np.ndarray, baseline_index: int) -> np.ndarray:
    """
    Extract similarity-to-baseline for each row.
    """
    return sim_mat[:, baseline_index]
