"""Corpus statistics + word-vector sanity check -> outputs/corpus_report.txt"""
import sys, json
from .preprocess import load_corpus, corpus_stats
from .embeddings import MagahiEmbeddings

corpus = load_corpus(sys.argv[1])
emb = MagahiEmbeddings.load(sys.argv[2] if len(sys.argv) > 2 else "outputs/emb.pkl")
lines = ["== corpus statistics ==", json.dumps(corpus_stats(corpus), ensure_ascii=False, indent=1),
         f"== embedding vocabulary: {len(emb.itos)} types (min_count={emb.min_count})", "== nearest neighbours =="]
for w in ["राजा", "रानी", "पानी", "घर", "माय", "बाबू", "गाँव", "दिन"]:
    lines.append(f"{w}: " + ", ".join(x for x, _ in emb.neighbours(w, 6)))
lines.append("== spelling-variant matching (char n-gram) ==")
for w in ["कतना", "दरवजा", "रसोइघर"]:
    lines.append(f"{w}: " + ", ".join(f"{x}({s:.2f})" for x, s in emb.fuzzy(w, 3)))
out = "\n".join(lines)
open("outputs/corpus_report.txt", "w", encoding="utf-8").write(out)
print(out)
