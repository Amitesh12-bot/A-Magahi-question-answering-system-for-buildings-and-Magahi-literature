"""Benchmark on magahi_qa_1000.json (1000 questions built from the corpus).
open-book  : the system may look the sentence up in the corpus.
closed-book: the gold sentence is removed from the index and the language model, so the system
             has to generalise (this is the honest test for blanks and sentence completion)."""
import os, sys, json, re, collections, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.litqa import LitQA, key, toks, quoted

L = LitQA("data/sentences.json", "data/qa_knowledge.json")
items = json.load(open("data/magahi_qa_1000.json", encoding="utf-8"))
TYPE = {"खाली स्थान": "BLANK", "अगला वाक्य": "NEXT", "वाक्य पूरा करें": "COMPLETE", "शब्द-अर्थ": "MEANING",
        "हिंदी→मगही": "REVERSE", "व्याकरण": "FAQ"}

def f1(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    ov = sum((ca & cb).values())
    if not ov: return 0.0
    p, r = ov / len(a), ov / len(b)
    return 2 * p * r / (p + r)

def gold_sentence(x):
    sec, a = x["section"], x["answer"]
    if sec == "खाली स्थान":
        return re.search(r"पूरा वाक्य:\s*(.+)", a).group(1)
    if sec == "वाक्य पूरा करें":
        return a
    return None

# for Hindi->Magahi several Magahi forms are valid ("एक रूप बताइए"): accept any form the dataset lists for that word
FORMS = collections.defaultdict(set)
for _x in items:
    if _x["section"] == "हिंदी→मगही":
        FORMS[quoted(_x["question"])[0]].add(re.search(r'मगही में "([^"]+)"', _x["answer"]).group(1))

R = collections.defaultdict(lambda: collections.Counter())
route_ok = 0
t0 = time.time()
for x in items:
    sec, q, a = x["section"], x["question"], x["answer"]
    typ = TYPE[sec]
    pred_type = (L.answer(q) or {}).get("type")
    route_ok += pred_type == typ
    R[typ]["n"] += 1
    if typ == "BLANK":
        gw = re.search(r'उत्तर:\s*"([^"]+)"', a).group(1)
        r = L.answer(q)
        R[typ]["open_ok"] += key(r["value"] or "") == key(gw)
        sid = L.key2ids.get(key(gold_sentence(x)), [])      # ALL copies of the sentence are removed
        if sid:
            R[typ]["cb_n"] += 1
            R[typ]["dups"] += len(sid) > 1
            with L.masked(sid):
                r = L.answer(q, exclude=sid)
            R[typ]["cb_top1"] += key(r["candidates"][0]) == key(gw)
            R[typ]["cb_top5"] += key(gw) in [key(c) for c in r["candidates"]]
    elif typ == "NEXT":
        r = L.answer(q)
        gold = quoted(a)[0] if quoted(a) else a
        R[typ]["open_ok"] += bool(r["value"]) and key(r["value"]) == key(gold)
    elif typ == "COMPLETE":
        gs = a
        pre = toks(re.sub(r'\.\.\.|…', ' ', q.split('\n')[-1]))
        r = L.answer(q)
        R[typ]["open_ok"] += key(r["value"]) == key(gs)
        sid = L.key2ids.get(key(gs), [])
        if sid:
            R[typ]["cb_n"] += 1
            R[typ]["dups"] += len(sid) > 1
            with L.masked(sid):
                r = L.answer(q, exclude=sid)
            gc, pc = toks(gs)[len(pre):], toks(r["value"])[len(pre):]
            R[typ]["cb_f1"] += f1(pc, gc) if pc else 0.0
            R[typ]["cb_firstword"] += bool(pc) and bool(gc) and pc[0] == gc[0]
            R[typ]["cb_exact"] += key(r["value"]) == key(gs)
    else:
        r = L.answer(q)
        if typ == "REVERSE":
            ok = bool(r) and (r["value"] in FORMS[quoted(q)[0]])
        else:
            gold = re.search(r'अर्थ है:\s*(.+?)[।.]?$', a).group(1) if typ == "MEANING" else a
            ok = bool(r) and key(r["value"] or "") == key(gold)
        R[typ]["open_ok"] += ok
        if not ok and typ == "FAQ": print("  FAQ miss:", q.replace("\n", " "), "->", r and r["answer"][:60])

print(f"routing (question type recognised): {route_ok}/{len(items)} = {route_ok/len(items):.1%}   [{time.time()-t0:.0f}s]\n")
tot_open = 0
for typ, c in R.items():
    n = c["n"]; tot_open += c["open_ok"]
    line = f"{typ:9s} n={n:3d}  open-book exact: {c['open_ok']/n:6.1%}"
    if "cb_n" in c and c["cb_n"]:
        m = c["cb_n"]
        if typ == "BLANK":
            line += f"   | dup-sentences {c['dups']} | closed-book (n={m}): top-1 {c['cb_top1']/m:.1%}  top-5 {c['cb_top5']/m:.1%}"
        else:
            line += f"   | dup-sentences {c['dups']} | closed-book (n={m}): next-word {c['cb_firstword']/m:.1%}  token-F1 {c['cb_f1']/m:.3f}  exact {c['cb_exact']/m:.1%}"
    print(line)
print(f"\noverall open-book exact: {tot_open}/{len(items)} = {tot_open/len(items):.1%}")
