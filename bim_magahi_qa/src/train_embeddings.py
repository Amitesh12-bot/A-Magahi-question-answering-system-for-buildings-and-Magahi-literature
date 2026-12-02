import sys, json
from .preprocess import load_corpus
from .embeddings import MagahiEmbeddings

corpus_dir = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else "outputs/emb.pkl"
emb = MagahiEmbeddings(dim=100, window=4, min_count=3).fit(load_corpus(corpus_dir))
emb.save(out)
print("vocab", len(emb.itos), "->", out)
