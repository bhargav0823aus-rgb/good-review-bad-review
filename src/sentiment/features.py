"""Turn each review into a row of ones and zeros: which words and word pairs does it contain?"""
from collections import Counter

import numpy as np
from scipy import sparse


def pieces(text, pairs=True):
    words = text.lower().split()
    out = set(words)
    if pairs:  # "not good" as one piece lets the model learn that it is not the same as "good"
        out |= {f"{a} {b}" for a, b in zip(words, words[1:])}
    return out


class Features:
    def __init__(self, pairs=True, at_least=2):
        self.pairs, self.at_least = pairs, at_least

    def fit(self, texts):
        counts = Counter(p for t in texts for p in pieces(t, self.pairs))
        self.names = sorted(p for p, c in counts.items() if c >= self.at_least)
        self.index = {p: i for i, p in enumerate(self.names)}
        return self

    def transform(self, texts):
        rows = [sorted(self.index[p] for p in pieces(t, self.pairs) if p in self.index) for t in texts]
        ends = np.cumsum([0] + [len(r) for r in rows])
        columns = np.array([i for r in rows for i in r], dtype=np.int64)
        return sparse.csr_matrix((np.ones(len(columns)), columns, ends), (len(texts), len(self.names)))
