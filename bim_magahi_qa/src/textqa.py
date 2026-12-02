"""Question answering over the raw Magahi text (blog / stories / songs) by passage retrieval.

Answers are *extractive*: the system returns the most relevant passages from the corpus, it does
not write new sentences. Words are normalised (see preprocess.normalize) so spelling variants
match, and query words not found in the corpus are snapped to the closest corpus word."""
import json, os, re, math
import numpy as np
from difflib import SequenceMatcher
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocess import normalize, tokenize

SOURCE_MG = {"blog": "लेख (पत्रिका)", "story": "कहानी", "sangeet": "गीत"}
QWORDS = {"केतना", "कतना", "कउन", "कौन", "कहाँ", "कहां", "कइसे", "कैसे", "काहे", "का", "की", "कि", "की", "हइ", "हई",
          "हे", "हय", "हो", "हके", "हलइ", "बारे", "में", "बतावऽ", "बताव", "देखाव", "कोई", "कुछ", "कोन"}


# function words (picked by hand from the corpus' most frequent words; content nouns such as
# दिन, घर, राजा, पानी, माय are deliberately NOT here)
FUNC = ("के में से हे कि आउ हल गेल पर तो त न हो सब ऊ ले लगल ई एक कर एगो हम नञ् रहल भी ला हइ जी ओकरा देलक चल जा का "
        "बाकी ओकर अब दे हथ जे भर करे ही कुछ दू उ रह इ कोई आ तब जब लेके तक हलन हमर अइसन एकरा अउ कह रहे गो अपने भेल "
        "देलन लग जाय हमरा कइसन कइसे").split()


def passages_from_sentences(S):
    """3-sentence windows (stride 2) inside one source; songs are already 30-word chunks."""
    P, i = [], 0
    while i < len(S):
        j = i
        while j < len(S) and S[j]["s"] == S[i]["s"]:
            j += 1
        block = [x["t"] for x in S[i:j]]
        step, win = (1, 1) if S[i]["s"] == "sangeet" else (2, 3)
        for k in range(0, len(block), step):
            t = ' '.join(block[k:k + win])
            if len(t.split()) >= 8:
                P.append({"s": S[i]["s"], "t": t})
        i = j
    return P


class TextQA:
    def __init__(self, sentences_path):
        self.P = passages_from_sentences(json.load(open(sentences_path, encoding='utf-8')))
        norm = [' '.join(normalize(w) for w in tokenize(p["t"])) for p in self.P]
        self.vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                   ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.X = self.vec.fit_transform(norm)
        self.vocab = {w for w in self.vec.vocabulary_ if ' ' not in w}
        self.stop = {normalize(w) for w in FUNC} | {normalize(q) for q in QWORDS}
        self.cv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 3))
        self.vlist = sorted(self.vocab)
        self.vm = self.cv.fit_transform(self.vlist)

    def _snap(self, w):
        if w in self.vocab or len(w) < 4:
            return w if w in self.vocab else None
        sims = (self.vm @ self.cv.transform([w]).T).toarray().ravel()
        i = int(sims.argmax())
        c = self.vlist[i]
        return c if max(sims[i], SequenceMatcher(None, w, c).ratio()) >= 0.8 else None

    def query_terms(self, q):
        toks = [normalize(t) for t in tokenize(q.replace('?', ' '))]
        terms = []
        for t in toks:
            if t in self.stop:
                continue
            s = self._snap(t)
            if s and s not in self.stop:
                terms.append(s)
        return terms

    def search(self, q, k=3, min_score=0.12, source=None, min_cover=0.6):
        terms = self.query_terms(q)
        if not terms:
            return [], terms
        qv = self.vec.transform([' '.join(terms)])
        sc = (self.X @ qv.T).toarray().ravel()
        if source:
            mask = np.array([p["s"] == source for p in self.P])
            sc = np.where(mask, sc, 0)
        hits, used = [], set()
        for i in np.argsort(-sc)[:k * 6]:
            if sc[i] < min_score:
                break
            key = self.P[i]["t"][:60]
            if key in used:
                continue
            used.add(key)
            ptoks = {normalize(t) for t in tokenize(self.P[i]["t"])}
            matched = [t for t in dict.fromkeys(terms) if t in ptoks]
            if len(matched) / len(set(terms)) < min_cover:      # passage must contain most query words
                continue
            hits.append({"source": self.P[i]["s"], "label": SOURCE_MG[self.P[i]["s"]], "text": self.P[i]["t"],
                         "score": round(float(sc[i]), 3), "matched": matched})
            if len(hits) == k:
                break
        return hits, terms
