"""Evaluation: hand-labelled Magahi questions; expected answers are computed independently
from the raw BIM JSON (not through the executor)."""
import json, sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.qa import MagahiBIMQA
from src.nlg import dnum

BIM = json.load(open("data/sample_bim.json", encoding="utf-8"))
E = BIM["elements"]
cnt = lambda c, st=None, kind=None: len([e for e in E if e["ifc_class"] == c and (st is None or e["storey"] == st)
                                         and (kind is None or e.get("kind") == kind)])
def space(name): return [e for e in E if e["ifc_class"] == "IfcSpace" and e.get("kind") == name]
sp = [e for e in E if e["ifc_class"] == "IfcSpace"]
walls = [e for e in E if e["ifc_class"] == "IfcWall"]

CASES = [  # query, expected intent, expected substring in answer
 ("मकान में केतना दरवाजा हइ?", "COUNT", dnum(cnt("IfcDoor"))),
 ("भूतल में केतना दरवाजा हइ?", "COUNT", dnum(cnt("IfcDoor", 0))),
 ("पहिला माला में केतना खिड़की हइ?", "COUNT", dnum(cnt("IfcWindow", 1))),
 ("केतना केवाड़ी हइ", "COUNT", dnum(cnt("IfcDoor"))),
 ("कतना खिरकी हइ?", "COUNT", dnum(cnt("IfcWindow"))),
 ("खिरकि केतना हइ", "COUNT", dnum(cnt("IfcWindow"))),
 ("मकान में कतना कमरा हइ?", "COUNT", dnum(cnt("IfcSpace"))),
 ("ई मकान में केतना माला हइ?", "COUNT", dnum(len(BIM["storeys"]))),
 ("ऊपर वला माला में केतना सुतेवला कमरा हइ?", "COUNT", dnum(cnt("IfcSpace", 1, "सुतेवला कमरा"))),
 ("केतना स्नानघर हइ?", "COUNT", dnum(cnt("IfcSpace", None, "स्नानघर"))),
 ("पहिला माला में केतना देवाल हइ?", "COUNT", dnum(cnt("IfcWall", 1))),
 ("केतना दिवाल हइ?", "COUNT", dnum(cnt("IfcWall"))),
 ("मकान में केतना सीढ़ी हइ?", "COUNT", dnum(cnt("IfcStair"))),
 ("भूतल में कउन-कउन कमरा हइ?", "LIST", space("बैठक")[0]["name"]),
 ("पहिला माला के कमरा के नाम बताव", "LIST", "पूजाघर"),
 ("सब दरवाजा के नाम बताव", "LIST", "दरवाजा - बरामदा"),
 ("रसोईघर के क्षेत्रफल केतना हइ?", "PROPERTY", dnum(space("रसोईघर")[0]["props"]["Area"])),
 ("बैठक केतना लंबा हइ?", "PROPERTY", dnum(space("बैठक")[0]["props"]["Length"])),
 ("बैठक के चौड़ाई केतना हइ?", "PROPERTY", dnum(space("बैठक")[0]["props"]["Width"])),
 ("बरामदा के रकबा केतना हइ?", "PROPERTY", dnum(space("बरामदा")[0]["props"]["Area"])),
 ("बैठक के उँचाई केतना हइ?", "PROPERTY", dnum(3.0)),
 ("बाहरी देवाल के मोटाई केतना हइ?", "PROPERTY", None),   # (class-level; checked for intent only)
 ("सबसे बड़ा कमरा कउन हइ?", "EXTREMUM", max(sp, key=lambda e: e["props"]["Area"])["name"]),
 ("सबसे छोटा कमरा कउन हइ?", "EXTREMUM", min(sp, key=lambda e: e["props"]["Area"])["name"]),
 ("पहिला माला में सबसे बड़ा कमरा कउन हइ?", "EXTREMUM",
  max([e for e in sp if e["storey"] == 1], key=lambda e: e["props"]["Area"])["name"]),
 ("सबसे लंबा देवाल कउन हइ?", "EXTREMUM", dnum(max(w["props"]["Length"] for w in walls))),
 ("रसोईघर कउन माला में हइ?", "LOCATE", "भूतल"),
 ("पूजाघर कहाँ हइ?", "LOCATE", "पहिला माला"),
 ("स्नानघर कहां हइ?", "LOCATE", "पहिला माला"),
 ("छत काहे के बनल हइ?", "MATERIAL", "कंक्रीट"),
 ("दरवाजा के सामग्री कउन हइ?", "MATERIAL", "लकड़ी"),
 ("खिड़की काहे के बनल हइ?", "MATERIAL", "काँच"),
 ("सब देवाल के कुल लंबाई केतना हइ?", "SUM", dnum(round(sum(w["props"]["Length"] for w in walls), 2))),
 ("सब कमरा के कुल क्षेत्रफल केतना हइ?", "SUM", dnum(round(sum(e["props"]["Area"] for e in sp), 2))),
 ("भूतल के कुल क्षेत्रफल केतना हइ कमरा के?", "SUM",
  dnum(round(sum(e["props"]["Area"] for e in sp if e["storey"] == 0), 2))),
 ("दूसरा माला में केतना कमरा हइ?", "COUNT", "नञ् हइ"),
 ("सबसे ऊँचा दरवाजा कउन हइ?", "EXTREMUM", "ऊँचा"),
 ("हमरा बतावऽ कि घर में कतना दरवजा हइ", "COUNT", dnum(cnt("IfcDoor"))),   # typo
 ("रसोइघर के क्षेत्रफल बतावऽ", "PROPERTY", dnum(space("रसोईघर")[0]["props"]["Area"])),  # typo
 ("बैठक आउ रसोईघर के क्षेत्रफल केतना हइ?", "PROPERTY",
  dnum(space("बैठक")[0]["props"]["Area"]) + " वर्ग मीटर हइ। रसोईघर के क्षेत्रफल " + dnum(space("रसोईघर")[0]["props"]["Area"])),
 ("केतना खिड़की आउ दरवाजा हइ?", "COUNT", dnum(cnt("IfcWindow")) + " गो खिड़की हइ। मकान में कुल " + dnum(cnt("IfcDoor")) + " गो दरवाजा"),
 # --- containment, comparison, average, yes/no, "lacking" ---
 ("बैठक में केतना खिड़की हइ?", "COUNT", "बैठक में कुल " + dnum(len([e for e in E if e["ifc_class"]=="IfcWindow" and e.get("in_space")=="बैठक"])) + " गो"),
 ("सुतेवला कमरा में केतना दरवाजा हइ?", "COUNT", "कुल " + dnum(len([e for e in E if e["ifc_class"]=="IfcDoor" and e.get("in_space","").startswith("सुतेवला कमरा")])) + " गो"),
 ("पहिला माला के सुतेवला कमरा में केतना खिड़की हइ?", "COUNT",
  "कुल " + dnum(len([e for e in E if e["ifc_class"]=="IfcWindow" and e["storey"]==1 and e.get("in_space","").startswith("सुतेवला कमरा")])) + " गो"),
 ("बरामदा में खिड़की हइ?", "EXISTS", "नञ्"),
 ("बैठक में खिड़की हइ?", "EXISTS", "हँ"),
 ("कउन कमरा में खिड़की नञ् हइ?", "WITHOUT", "बरामदा, पूजाघर में खिड़की नञ् हइ।"),
 ("10 वर्ग मीटर से बड़ा कमरा केतना हइ?", "COUNT_WHERE", "कुल " + dnum(len([e for e in sp if e["props"]["Area"] > 10])) + " गो"),
 ("5 वर्ग मीटर से कम कमरा केतना हइ?", "COUNT_WHERE", "कुल " + dnum(len([e for e in sp if e["props"]["Area"] < 5])) + " गो"),
 ("10 वर्ग मीटर से बेसी कमरा कउन-कउन हइ?", "LIST_WHERE", "बैठक (" + dnum(space("बैठक")[0]["props"]["Area"])),
 ("कमरा के औसत क्षेत्रफल केतना हइ?", "AVG", dnum(round(sum(e["props"]["Area"] for e in sp) / len(sp), 2))),
 ("रसोईघर के दरवाजा के चौड़ाई केतना हइ?", "PROPERTY", "०.९ मीटर"),
 # out-of-domain / unanswerable: must be rejected, not hallucinated
 ("आज मौसम कइसन हइ?", "UNKNOWN", "नञ् समझ"),
 ("तोहर नाम का हइ?", "UNKNOWN", "नञ् समझ"),
]

if __name__ == "__main__":
    qa = MagahiBIMQA("data/sample_bim.json", sys.argv[1] if len(sys.argv) > 1 else "outputs/emb.pkl")
    ok_i = ok_a = 0
    bad = []
    for q, intent, frag in CASES:
        ans, f = qa.ask(q, True)
        i_ok = f.intent == intent
        a_ok = i_ok and (frag is None or frag in ans)
        ok_i += i_ok; ok_a += a_ok
        if not a_ok: bad.append((q, intent, f.intent, frag, ans))
    n = len(CASES)
    print(f"intent accuracy : {ok_i}/{n} = {ok_i/n:.1%}")
    print(f"answer accuracy : {ok_a}/{n} = {ok_a/n:.1%}")
    for b in bad: print("FAIL", b)
