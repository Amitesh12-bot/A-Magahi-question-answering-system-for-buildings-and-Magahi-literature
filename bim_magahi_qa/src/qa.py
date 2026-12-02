"""End-to-end Magahi question answering over a BIM model.
usage:  python -m src.qa --bim data/sample_bim.json [--emb outputs/emb.pkl] ["सवाल"]"""
import argparse, os, sys
from .nlu import QueryParser
from .executor import BIM, run
from .nlg import generate
from .embeddings import MagahiEmbeddings


class MagahiBIMQA:
    def __init__(self, bim_path, emb_path=None):
        self.bim = BIM.load(bim_path)
        emb = MagahiEmbeddings.load(emb_path) if emb_path and os.path.exists(emb_path) else None
        self.parser = QueryParser(emb)

    def ask(self, q, debug=False):
        frames = self.parser.parse_all(q)
        a = " ".join(generate(self.bim, run(self.bim, g)) for g in frames)
        return (a, frames[0]) if debug else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bim", default="data/sample_bim.json")
    ap.add_argument("--emb", default="outputs/emb.pkl")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("question", nargs="*")
    a = ap.parse_args()
    qa = MagahiBIMQA(a.bim, a.emb)
    qs = [" ".join(a.question)] if a.question else None
    if qs:
        for q in qs:
            ans, f = qa.ask(q, True)
            print(ans)
            if a.debug: print(f.to_dict())
    else:
        print("सवाल पूछऽ (बंद करे ला 'q'):")
        for line in sys.stdin:
            line = line.strip()
            if line in ("q", "quit"): break
            if line:
                ans, f = qa.ask(line, True)
                print(ans)
                if a.debug: print(f.to_dict())


if __name__ == "__main__":
    main()
