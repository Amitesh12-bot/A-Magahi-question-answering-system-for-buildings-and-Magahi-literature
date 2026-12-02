"""Sanity evaluation of the text retriever (known-item search + out-of-domain rejection).
Known-item: pick a passage, build a query from 5 of its content words (one with a spelling change),
check whether the same passage is retrieved. This is an EASY test (the answer text contains the
query words) - it checks the machinery, not answer quality."""
import os, sys, random, re
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.textqa import TextQA
from src.preprocess import tokenize, normalize

T = TextQA("data/sentences.json")
random.seed(7)
idx = random.sample(range(len(T.P)), 300)
h1 = h5 = n = 0
for i in idx:
    words = [w for w in tokenize(T.P[i]["t"]) if normalize(w) not in T.stop and len(w) > 2]
    if len(words) < 6:
        continue
    q = random.sample(words, 5)
    q[0] = q[0].replace("ा", "") if "ा" in q[0] else q[0]       # perturb one word
    hits, _ = T.search(" ".join(q), k=5, min_score=0.0, min_cover=0.0)
    texts = [h["text"] for h in hits]
    n += 1
    h1 += bool(texts) and texts[0] == T.P[i]["t"]
    h5 += T.P[i]["t"] in texts
print(f"known-item (n={n}):  hit@1 {h1/n:.1%}   hit@5 {h5/n:.1%}")

ood = ["आज मौसम कइसन हइ?", "xyz qwerty asdf", "क्रिकेट विश्व कप कउन जीतल?", "शेयर बाजार आज केतना चढ़ल?",
       "कंप्यूटर प्रोग्राम कइसे बनावल जा हइ?", "पेट्रोल के दाम केतना हइ?", "इंटरनेट बैंकिंग कइसे करऽ हइ?", "मोबाइल फोन के कीमत"]
rej = sum(1 for q in ood if not T.search(q)[0])
print(f"out-of-domain rejected: {rej}/{len(ood)}")
for q in ood:
    h, _ = T.search(q)
    if h: print("  answered (score %.2f):" % h[0]["score"], q)
