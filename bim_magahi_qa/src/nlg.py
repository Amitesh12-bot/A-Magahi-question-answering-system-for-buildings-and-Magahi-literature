"""Magahi answer generation (template based)."""
from .lexicon import CLASS_NOUN_MG, PROP_MG, PROP_UNIT, MATERIAL_MG

DEV_DIGITS = str.maketrans('0123456789', '०१२३४५६७८९')


def dnum(x):
    s = f"{x:.2f}".rstrip('0').rstrip('.') if isinstance(x, float) else str(x)
    return s.translate(DEV_DIGITS)


ORD_MG = {0: "भूतल", 1: "पहिला माला", 2: "दोसर माला", 3: "तेसर माला"}
MAX_ADJ = {"Area": "बड़ा", "Length": "लंबा", "Width": "चौड़ा", "Height": "ऊँचा", "Thickness": "मोटा"}
MIN_ADJ = {"Area": "छोटा", "Length": "छोटा", "Width": "कम चौड़ा", "Height": "कम ऊँचा", "Thickness": "पातर"}


def scope(bim, f):
    st = None
    if f.storey is not None:
        lv = bim.top if f.storey == "TOP" else f.storey
        st = bim.storey_name(lv) or ORD_MG.get(lv, 'ऊ माला')
    if getattr(f, "container", None):
        return f"{st} के {f.container} में" if st else f"{f.container} में"
    return f"{st} में" if st else "मकान में"


def noun(f):
    if f.kind:
        return f.kind
    if f.slab_type == "ROOF":
        return "छत"
    if f.slab_type == "FLOOR":
        return "फर्श"
    return CLASS_NOUN_MG.get(f.ifc_class, "चीज")


def generate(bim, r):
    k = r["kind"]
    if k == "UNKNOWN":
        return "माफ करऽ, तोहर सवाल हम नञ् समझ सकलिअइ। दोसर तरीका से पूछऽ।"
    f = r["frame"]
    sc, nn = scope(bim, f), noun(f)
    if f.storey not in (None, "TOP") and bim.storey_name(f.storey) is None:
        return f"ई मकान में {ORD_MG.get(f.storey, 'ऊ')} नञ् हइ।"
    if k == "WITHOUT":
        tn = CLASS_NOUN_MG.get(f.target_class, "चीज")
        pre = "" if f.storey is None else sc.replace(" में", "") + " के "
        if not r["items"]:
            return f"{sc} सब कमरा में {tn} हइ।"
        return f"{pre}{', '.join(r['items'])} में {tn} नञ् हइ।"
    if k == "WHERE":
        op, val = f.compare
        more = "बेसी" if op == ">" else "कम"
        head = f"{sc} {dnum(val)} {PROP_UNIT[f.prop]} से {more} {PROP_MG[f.prop]} वला {nn}"
        if not r["items"]:
            return f"{sc} अइसन कोई {nn} नञ् हइ।"
        if r["count_only"]:
            return f"{head} कुल {dnum(len(r['items']))} गो हइ।"
        return f"{head} {dnum(len(r['items']))} गो हइ: " + ", ".join(f"{n} ({dnum(v)} {PROP_UNIT[f.prop]})" for n, v in r["items"]) + "।"
    if k == "AVG":
        return f"{sc} सब {nn} के औसत {PROP_MG[f.prop]} {dnum(r['value'])} {PROP_UNIT[f.prop]} हइ।"
    if k == "EXISTS":
        if r["n"] == 0:
            return f"नञ्, {sc} कोई {nn} नञ् हइ।"
        return f"हँ, {sc} {dnum(r['n'])} गो {nn} हइ।"
    if k == "EMPTY":
        return "ई जानकारी हमरा मिललइ नञ्।"
    if k == "COUNT":
        if f.ifc_class == "IfcBuildingStorey":
            return f"ई मकान में कुल {dnum(r['n'])} गो माला हइ।"
        if r["n"] == 0:
            return f"{sc} कोई {nn} नञ् हइ।"
        return f"{sc} कुल {dnum(r['n'])} गो {nn} हइ।"
    if k == "LIST":
        if not r["items"]:
            return f"{sc} कोई {nn} नञ् हइ।"
        return f"{sc} {dnum(len(r['items']))} गो {nn} हइ: " + ", ".join(r["items"]) + "।"
    if k == "LOCATE":
        if not r["items"]:
            return f"{nn} नञ् मिललइ।"
        return " ".join(f"{n} {s} में हइ।" for n, s in r["items"])
    if k == "MATERIAL":
        if not r["items"]:
            return f"{nn} के सामग्री के जानकारी नञ् मिललइ।"
        mats = sorted({MATERIAL_MG.get(m, m) for _, m in r["items"]})
        return f"{sc} {nn} {', '.join(mats)} के बनल हइ।"
    if k == "SUM":
        return f"{sc} सब {nn} के कुल {PROP_MG[f.prop]} {dnum(r['value'])} {PROP_UNIT[f.prop]} हइ।"
    if k == "EXTREMUM":
        adj = (MIN_ADJ if f.extremum == "min" else MAX_ADJ)[f.prop]
        return f"{sc} सबसे {adj} {nn} {r['name']} हइ, जेकर {PROP_MG[f.prop]} {dnum(r['value'])} {PROP_UNIT[f.prop]} हइ।"
    if k == "PROPERTY":
        if not r["items"]:
            return f"{nn} के {PROP_MG[f.prop]} के जानकारी नञ् मिललइ।"
        vals = {v for _, v in r["items"]}
        if len(vals) == 1 and len(r["items"]) > 1:
            return f"{sc} सब {nn} के {PROP_MG[f.prop]} {dnum(vals.pop())} {PROP_UNIT[f.prop]} हइ।"
        return " ".join(f"{n} के {PROP_MG[f.prop]} {dnum(v)} {PROP_UNIT[f.prop]} हइ।" for n, v in r["items"])
    return "माफ करऽ, जवाब नञ् बन सकल।"
