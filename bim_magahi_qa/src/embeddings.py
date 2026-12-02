"""Magahi word representations trained from the provided corpora (no external models).

1. PPMI + truncated SVD word vectors -> semantic neighbours
2. Character n-gram vectors          -> fuzzy matching of spelling variants / typos
"""
import numpy as np, pickle
from collections import defaultdict
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocess import build_vocab, normalize


class MagahiEmbeddings:
    def __init__(self, dim=100, window=4, min_count=3):
        self.dim, self.window, self.min_count = dim, window, min_count
        self.itos, self.stoi, self.vecs, self.counts = [], {}, None, {}
        self.cv, self.cmat = None, None

    def fit(self, corpus):
        sents, vocab, _ = build_vocab(corpus, self.min_count)
        self.counts = vocab
        self.itos = sorted(vocab, key=lambda w: -vocab[w])
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        V = len(self.itos)
        co = defaultdict(float)
        for s in sents:
            ids = [self.stoi[w] for w in s if w in self.stoi]
            for i, a in enumerate(ids):
                for j in range(max(0, i - self.window), min(len(ids), i + self.window + 1)):
                    if i != j:
                        co[(a, ids[j])] += 1.0 / abs(i - j)
        rows, cols, vals = zip(*[(a, b, v) for (a, b), v in co.items()])
        M = csr_matrix((vals, (rows, cols)), shape=(V, V))
        total = M.sum()
        rs = np.asarray(M.sum(1)).ravel()
        cs = np.asarray(M.sum(0)).ravel() ** 0.75
        cs = cs / cs.sum() * total
        M = M.tocoo()
        pmi = np.maximum(np.log((M.data * total) / (rs[M.row] * cs[M.col] + 1e-9) + 1e-9), 0)
        P = csr_matrix((pmi, (M.row, M.col)), shape=(V, V))
        U, S, _ = svds(P, k=min(self.dim, V - 2))
        X = U * np.sqrt(S)
        X /= (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
        self.vecs = X.astype(np.float32)
        self.cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        self.cmat = self.cv.fit_transform(self.itos)
        return self

    def neighbours(self, word, k=8, min_freq=15):
        w = normalize(word)
        if w not in self.stoi:
            return []
        sims = self.vecs @ self.vecs[self.stoi[w]]
        out = []
        for i in np.argsort(-sims)[1:]:
            if self.counts[self.itos[i]] >= min_freq:
                out.append((self.itos[i], float(sims[i])))
            if len(out) == k:
                break
        return out

    def fuzzy(self, word, k=5):
        q = self.cv.transform([normalize(word)])
        sims = (self.cmat @ q.T).toarray().ravel()
        idx = np.argsort(-sims)[:k]
        return [(self.itos[i], float(sims[i])) for i in idx]

    def save(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
