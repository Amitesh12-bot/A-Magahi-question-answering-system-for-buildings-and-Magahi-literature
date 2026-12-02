"""Do questions reach the right component? BIM questions -> bim, the 1000 literature questions -> lit."""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.assistant import Assistant
from tests.eval import CASES

A = Assistant(verbose=False)
bim_ok = sum(1 for q, intent, frag in CASES if intent != "UNKNOWN" and A.ask(q)["source"] == "bim")
n_bim = sum(1 for q, intent, frag in CASES if intent != "UNKNOWN")
print(f"BIM questions routed to the building model: {bim_ok}/{n_bim}")
items = json.load(open("data/magahi_qa_1000.json", encoding="utf-8"))
c = collections.Counter(A.ask(x["question"])["source"] for x in items)
print("1000-QA questions routed to:", dict(c))
ood = ["आज मौसम कइसन हइ?", "xyz qwerty asdf", "शेयर बाजार आज केतना चढ़ल?"]
print("out-of-domain ->", [A.ask(q)["source"] for q in ood])
