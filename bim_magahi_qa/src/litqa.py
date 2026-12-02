"""Question answering about the Magahi literature (story / blog corpus) + the 1000-QA knowledge base.

Question types it recognises (the same types as magahi_qa_1000.json):
  BLANK    "खाली जगह भरिए: ऊ _____ कि ..."        -> fills the gap
  NEXT     "इस मगही वाक्य के ठीक बाद ... \"...\""   -> the following sentence of the text
  COMPLETE "वाक्य पूरा कीजिए: बिसेसरा के रगेद ..."  -> completes the sentence
  MEANING  "... शब्द \"आउ\" का हिंदी अर्थ क्या है?"  -> glossary
  REVERSE  "हिंदी शब्द \"और\" के लिए मगही में ..."  -> reverse glossary
  FAQ      grammar / language facts (22 entries)

Two modes of working:
  open-book   the sentence is in the corpus -> found by lookup (exact)
  closed-book not in the corpus -> a trigram language model (trained on the corpus) guesses;
              such answers are flagged as guesses.
"""
import json, re, math, collections
from contextlib import contextmanager
from sklearn.feature_extraction.text import TfidfVectorizer
from .preprocess import normalize, TOKEN_RE

BOS, EOS = "<s>", "</s>"


def key(s):
    return re.sub(r'[^\u0900-\u0963\u0966-\u097F0-9]', '', s)


def toks(s):
    return TOKEN_RE.findall(s)


def tidy(s):
    return re.sub(r'\s+([।,?!])', r'\1', s)


def quoted(s):
    return re.findall(r'["“]([^"”]+)["”]', s)


class LitQA:
    def __init__(self, sentences_path, knowledge_path, pool_size=6000):
        self.S = json.load(open(sentences_path, encoding='utf-8'))
        K = json.load(open(knowledge_path, encoding='utf-8'))
        self.gloss = {normalize(k): (k, v) for k, v in K["glossary"].items()}
        self.rev = {normalize(k): (k, v) for k, v in K["reverse"].items()}
        self.faq = K["faq"]
        self.T = [toks(x["t"]) for x in self.S]
        # exact-sentence index
        self.key2ids = collections.defaultdict(list)
        for i, x in enumerate(self.S):
            self.key2ids[key(x["t"])].append(i)
        # blank index: (tokens without position i, i) -> [(word, sentence id)]
        self.blank = collections.defaultdict(list)
        for sid, T in enumerate(self.T):
            if 3 <= len(T) <= 40:
                for i, w in enumerate(T):
                    self.blank[(tuple(T[:i] + T[i + 1:]), i)].append((w, sid))
        self.first = collections.defaultdict(list)
        for sid, T in enumerate(self.T):
            if T:
                self.first[T[0]].append(sid)
        self._build_lm(pool_size)
        # FAQ + fuzzy sentence search
        self.fv = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4))
        self.fm = self.fv.fit_transform([f["q"] for f in self.faq])
        self._sv = None

    # ------------------------------------------------------------------ language model
    def _ngrams(self, T):
        s = [BOS, BOS] + T + [EOS]
        for i in range(2, len(s)):
            yield s[i - 2], s[i - 1], s[i]

    def _build_lm(self, pool_size):
        self.n3 = collections.defaultdict(collections.Counter)   # (a,b) -> {x: count}
        self.t3 = collections.Counter()                          # (a,b) -> total
        self.n2 = collections.defaultdict(collections.Counter)   # b -> {x: count}
        self.t2 = collections.Counter()
        self.c1 = collections.Counter()
        for T in self.T:
            for a, b, x in self._ngrams(T):
                self._add(a, b, x, 1)
        self.V = len(self.c1)
        pool = [w for w, _ in self.c1.most_common(pool_size + 5) if w not in (BOS, EOS)]
        self.pool = pool[:pool_size]

    def _add(self, a, b, x, d):
        self.n3[(a, b)][x] += d; self.t3[(a, b)] += d
        self.n2[b][x] += d; self.t2[b] += d
        self.c1[x] += d
        self.N = getattr(self, 'N', 0) + d

    @staticmethod
    def _ex(exclude):
        if exclude is None: return set()
        return {exclude} if isinstance(exclude, int) else set(exclude)

    @contextmanager
    def masked(self, sids):
        """temporarily remove sentences from the language model (for honest closed-book tests)"""
        sids = [sids] if isinstance(sids, int) else list(sids)
        grams = [g for sid in sids for g in self._ngrams(self.T[sid])]
        for a, b, x in grams: self._add(a, b, x, -1)
        try:
            yield
        finally:
            for a, b, x in grams: self._add(a, b, x, 1)

    def p(self, x, a, b):
        t3, t2 = self.t3.get((a, b), 0), self.t2.get(b, 0)
        p3 = self.n3[(a, b)][x] / t3 if t3 > 0 and (a, b) in self.n3 else 0.0
        p2 = self.n2[b][x] / t2 if t2 > 0 and b in self.n2 else 0.0
        p1 = (self.c1.get(x, 0) + 0.1) / (self.N + 0.1 * self.V)
        return 0.6 * p3 + 0.3 * p2 + 0.1 * p1

    # ------------------------------------------------------------------ solvers
    def solve_blank(self, text, exclude=None, topk=5):
        parts = re.split(r'_{3,}', text, maxsplit=1)
        L, R = toks(parts[0]), toks(parts[1]) if len(parts) > 1 else []
        ex = self._ex(exclude)
        hit = [(w, sid) for w, sid in self.blank.get((tuple(L + R), len(L)), []) if sid not in ex]
        if hit:
            w, sid = hit[0]
            full = ' '.join(L + [w] + R)
            return {"mode": "open", "candidates": [w], "sentence": self.S[sid]["t"], "full": full}
        l2, l1 = ([BOS, BOS] + L)[-2:]
        r = R[:2]
        scored = []
        for w in self.pool:
            s = math.log(self.p(w, l2, l1))
            nxt = r + [EOS] * (2 - len(r))
            s += math.log(self.p(nxt[0], l1, w)) + math.log(self.p(nxt[1], w, nxt[0]))
            scored.append((s, w))
        scored.sort(reverse=True)
        c = [w for _, w in scored[:topk]]
        return {"mode": "guess", "candidates": c, "full": ' '.join(L + [c[0]] + R)}

    def solve_next(self, sentence, exclude=None):
        ex = self._ex(exclude)
        ids = [i for i in self.key2ids.get(key(sentence), []) if i not in ex]
        for i in ids:
            if i + 1 < len(self.S) and self.S[i + 1]["s"] == self.S[i]["s"]:
                return {"mode": "open", "sentence": self.S[i + 1]["t"]}
        # fuzzy: nearest corpus sentence (word tf-idf), then its successor
        if self._sv is None:
            self._sv = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False, sublinear_tf=True)
            self._sm = self._sv.fit_transform([' '.join(normalize(w) for w in T) for T in self.T])
        q = self._sv.transform([' '.join(normalize(w) for w in toks(sentence))])
        sims = (self._sm @ q.T).toarray().ravel()
        i = int(sims.argmax())
        if sims[i] >= 0.85 and i not in ex and i + 1 < len(self.S):
            return {"mode": "similar", "sentence": self.S[i + 1]["t"], "matched": self.S[i]["t"]}
        return None

    def solve_complete(self, prefix, exclude=None, max_len=14):
        P = toks(prefix)
        if not P:
            return None
        ex = self._ex(exclude)
        for sid in self.first.get(P[0], []):
            if sid not in ex and self.T[sid][:len(P)] == P and len(self.T[sid]) > len(P):
                return {"mode": "open", "sentence": self.S[sid]["t"]}
        out = list(P)
        for _ in range(max_len):                              # greedy trigram decoding
            a, b = ([BOS, BOS] + out)[-2], ([BOS, BOS] + out)[-1]
            cand = self.n3.get((a, b)) or self.n2.get(b)
            cand = {w: c for w, c in (cand or {}).items() if c > 0}
            if not cand:
                break
            w = max(cand, key=cand.get)
            if w == EOS or (len(out) > 3 and out[-1] == w):
                break
            out.append(w)
        return {"mode": "guess", "sentence": ' '.join(out) + '।'}

    def meaning(self, word):
        e = self.gloss.get(normalize(word))
        return e

    def reverse(self, word):
        return self.rev.get(normalize(word))

    def examples(self, word, n=2):
        w = normalize(word)
        out = []
        for sid, T in enumerate(self.T):
            if self.S[sid]["s"] != "sangeet" and w in (normalize(t) for t in T):
                out.append(self.S[sid]["t"])
                if len(out) == n:
                    break
        return out

    def faq_answer(self, q, th=0.45):
        sims = (self.fm @ self.fv.transform([q]).T).toarray().ravel()
        i = int(sims.argmax())
        return (self.faq[i], float(sims[i])) if sims[i] >= th else (None, float(sims[i]))

    # ------------------------------------------------------------------ routing
    @staticmethod
    def classify(q):
        qs = quoted(q)
        if re.search(r'_{3,}', q):
            return "BLANK"
        if ('ठीक बाद' in q or 'अगला वाक्य' in q or 'अगिला वाक्य' in q) and qs:
            return "NEXT"
        if 'वाक्य पूरा' in q or q.strip().endswith(('...', '…')):
            return "COMPLETE"
        if ('मगही में' in q or 'मगही के लिए' in q) and 'हिंदी' in q and qs:
            return "REVERSE"
        if re.search(r'अर्थ|मतलब|माने', q) and (qs or re.search(r'\S+\s+के\s+(?:अर्थ|मतलब|माने)', q)):
            return "MEANING"
        return None

    def answer(self, q, exclude=None, loose_faq=True):
        """returns dict(type, answer, value, mode) or None when the question is not a literature question"""
        f, sc = self.faq_answer(q, th=0.7)              # near-exact match of a known grammar/FAQ question
        if f:
            return {"type": "FAQ", "mode": "open", "value": f["a"], "answer": f["a"], "question": f["q"], "score": sc}
        t = self.classify(q)
        qs = quoted(q)
        if t == "BLANK":
            body = next(l for l in q.split('\n') if re.search(r'_{3,}', l))
            if ':' in body.split('_')[0]:
                body = body.split(':', 1)[1]
            r = self.solve_blank(body, exclude)
            w = r["candidates"][0]
            ans = f'उत्तर: "{w}"\nपूरा वाक्य: {tidy(r["full"])}'
            if r["mode"] == "guess":
                ans += "\n(ई अंदाज हइ: पाठ में ई वाक्य नञ् मिललइ; भाषा-मॉडल से चुनल। दोसर संभावना: " + ", ".join(r["candidates"][1:4]) + ")"
            return {"type": t, "mode": r["mode"], "value": w, "candidates": r["candidates"], "answer": ans}
        if t == "NEXT":
            r = self.solve_next(qs[-1], exclude)
            if not r:
                return {"type": t, "mode": "none", "value": None, "answer": "ई वाक्य हमरा पाठ में नञ् मिललइ, एहि से अगला वाक्य नञ् बता सकऽ हिअइ।"}
            ans = f'"{tidy(r["sentence"])}"'
            if r["mode"] == "similar":
                ans += f'\n(मिलते-जुलते वाक्य के बाद के: "{tidy(r["matched"])}")'
            return {"type": t, "mode": r["mode"], "value": r["sentence"], "answer": ans}
        if t == "COMPLETE":
            lines = [l for l in q.split('\n') if l.strip()]
            prefix = lines[-1]
            if 'पूरा' in prefix and ':' in prefix:
                prefix = prefix.split(':', 1)[1]
            prefix = prefix.replace('...', ' ').replace('…', ' ')
            r = self.solve_complete(prefix, exclude)
            ans = tidy(r["sentence"])
            if r["mode"] == "guess":
                ans += "\n(ई अंदाज हइ: पाठ में ई वाक्य नञ् मिललइ; भाषा-मॉडल से बनल।)"
            return {"type": t, "mode": r["mode"], "value": r["sentence"], "answer": ans}
        if t == "REVERSE":
            e = self.reverse(qs[0])
            if e:
                return {"type": t, "mode": "open", "value": e[1][0], "answer": f'मगही में "{e[1][0]}"।'}
            return {"type": t, "mode": "none", "value": None, "answer": "ई हिंदी शब्द शब्दकोश में नञ् मिललइ।"}
        if t == "MEANING":
            w = qs[-1] if qs else re.search(r'(\S+)\s+के\s+(?:अर्थ|मतलब|माने)', q).group(1)
            e = self.meaning(w)
            if e:
                return {"type": t, "mode": "open", "value": e[1][0], "answer": f'"{e[0]}" का अर्थ है: {e[1][0]}।'}
            ex = self.examples(w)
            ans = f'"{w}" शब्दकोश (86 शब्द) में नञ् मिललइ।'
            if ex:
                ans += "\nपाठ में ई शब्द एहि तरह आयल हे:\n- " + "\n- ".join(ex)
            return {"type": t, "mode": "none", "value": None, "answer": ans}
        if loose_faq:
            f, sc = self.faq_answer(q)
            if f:
                return {"type": "FAQ", "mode": "open", "value": f["a"], "answer": f["a"], "question": f["q"], "score": sc}
        return None
