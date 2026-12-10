"""Pure-local hybrid semantic (TF-IDF + SVD) + BM25 ranker for offline Stage 2 execution."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


_TOKEN_RE = re.compile(r"[a-zA-Z0-9_\.\-/]+")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "") if len(t) > 1]


class HybridLocalRanker:
    """Combines BM25 lexical precision with character/word n-gram TF-IDF cosine similarity."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b

    def score_documents(self, query: str, documents: Sequence[str]) -> List[Tuple[int, float]]:
        """Return `(doc_index, score)` sorted descending by fused BM25 + TF-IDF score."""
        if not documents or not query.strip():
            return []

        bm25_scores = self._bm25_scores(query, documents)
        tfidf_scores = self._tfidf_scores(query, documents)

        # Min-max normalize both signals for stable fusion
        bm25_norm = self._normalize(bm25_scores)
        tfidf_norm = self._normalize(tfidf_scores)

        q_lower = query.lower().strip()
        fused: List[Tuple[int, float]] = []
        for idx, doc in enumerate(documents):
            exact_boost = 0.25 if q_lower in doc.lower() else 0.0
            score = 0.55 * bm25_norm[idx] + 0.45 * tfidf_norm[idx] + exact_boost
            if score > 0.02:
                fused.append((idx, float(score)))

        fused.sort(key=lambda item: item[1], reverse=True)
        return fused

    def _bm25_scores(self, query: str, documents: Sequence[str]) -> List[float]:
        q_tokens = tokenize(query)
        if not q_tokens:
            return [0.0] * len(documents)

        doc_tokens = [tokenize(doc) for doc in documents]
        n_docs = len(doc_tokens)
        avgdl = sum(len(dt) for dt in doc_tokens) / max(1, n_docs)

        df: Counter[str] = Counter()
        for dt in doc_tokens:
            for tok in set(dt):
                df[tok] += 1

        scores: List[float] = []
        for dt in doc_tokens:
            dl = len(dt)
            if dl == 0:
                scores.append(0.0)
                continue
            tf = Counter(dt)
            s = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                freq = tf[term]
                idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / max(1.0, avgdl)))
                s += idf * (freq * (self.k1 + 1.0)) / max(1e-9, denom)
            scores.append(s)
        return scores

    @staticmethod
    def _tfidf_scores(query: str, documents: Sequence[str]) -> List[float]:
        if len(documents) == 1:
            q_set = set(tokenize(query))
            d_set = set(tokenize(documents[0]))
            if not q_set or not d_set:
                return [0.0]
            return [len(q_set & d_set) / math.sqrt(len(q_set) * len(d_set))]

        try:
            vec = TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                token_pattern=r"[a-zA-Z0-9_\.\-/]+",
                lowercase=True,
                sublinear_tf=True,
            )
            matrix = vec.fit_transform(list(documents) + [query])
            sims = cosine_similarity(matrix[-1:], matrix[:-1]).flatten()
            return [float(x) for x in sims]
        except Exception:
            return [0.0] * len(documents)

    @staticmethod
    def _normalize(vals: List[float]) -> List[float]:
        if not vals:
            return []
        max_v = max(vals)
        if max_v <= 1e-12:
            return [0.0] * len(vals)
        arr = np.asarray(vals, dtype=float) / max_v
        return [float(x) for x in arr]
