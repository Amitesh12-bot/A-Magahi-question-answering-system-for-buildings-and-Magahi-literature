"""One entry point for every kind of question.

auto routing:  literature question types (blank / next sentence / completion / meaning ...)
            -> building-model (BIM) question
            -> grammar FAQ (loose match)
            -> passage search in the raw Magahi text
            -> "not found"
"""
import os, sys
from .qa import MagahiBIMQA
from .litqa import LitQA
from .textqa import TextQA

NOT_FOUND = "माफ करऽ, ई सवाल के जवाब हमरा नञ् मिललइ। मकान, कहानी/लेख या शब्द के बारे में दोसर तरीका से पूछऽ।"


class Assistant:
    def __init__(self, bim="data/sample_bim.json", emb="outputs/emb.pkl", data_dir="data", verbose=True):
        if verbose: print("loading building model ...", flush=True)
        try:
            self.bim = MagahiBIMQA(bim, emb)
        except Exception as e:
            print("note: word vectors not loaded (", e, ")")
            self.bim = MagahiBIMQA(bim, None)
        if verbose: print("loading literature index (about 10 seconds) ...", flush=True)
        S, K = os.path.join(data_dir, "sentences.json"), os.path.join(data_dir, "qa_knowledge.json")
        self.lit = LitQA(S, K)
        self.text = TextQA(S)

    def _bim(self, q):
        ans, f = self.bim.ask(q, True)
        if f.intent == "UNKNOWN":
            return None
        return {"source": "bim", "type": f.intent, "answer": ans, "frame": f.to_dict(), "passages": []}

    def _text(self, q):
        hits, terms = self.text.search(q, k=3)
        if not hits:
            return None
        return {"source": "text", "type": "PASSAGES", "passages": hits, "frame": None,
                "answer": f"पाठ में से सबसे मिलल-जुलल {len(hits)} अंश (खोजल शब्द: {', '.join(terms)}):"}

    def ask(self, q, mode="auto"):
        q = q.strip()
        if not q:
            return {"source": "none", "type": "EMPTY", "answer": NOT_FOUND, "passages": [], "frame": None}
        if mode == "bim":
            return self._bim(q) or {"source": "none", "type": "UNKNOWN", "passages": [], "frame": None,
                                    "answer": "माफ करऽ, तोहर सवाल हम नञ् समझ सकलिअइ। दोसर तरीका से पूछऽ।"}
        r = self.lit.answer(q, loose_faq=(mode == "lit"))
        if r:
            return {"source": "lit", "type": r["type"], "answer": r["answer"], "passages": [], "frame": None,
                    "mode": r["mode"]}
        if mode == "auto":
            b = self._bim(q)
            if b:
                return b
            r = self.lit.answer(q, loose_faq=True)
            if r:
                return {"source": "lit", "type": r["type"], "answer": r["answer"], "passages": [], "frame": None,
                        "mode": r["mode"]}
        t = self._text(q)
        return t or {"source": "none", "type": "NOT_FOUND", "answer": NOT_FOUND, "passages": [], "frame": None}


def main():
    a = Assistant()
    qs = [" ".join(sys.argv[1:])] if len(sys.argv) > 1 else None
    for q in (qs or iter(lambda: input("सवाल> "), "q")):
        r = a.ask(q)
        print(r["answer"])
        for p in r["passages"]:
            print(f' - [{p["label"]}] {p["text"]}')


if __name__ == "__main__":
    main()
