"""Executes a semantic Frame against a BIM model (JSON, IFC-like)."""
import json


class BIM:
    def __init__(self, data):
        self.data = data
        self.storeys = data["storeys"]
        self.elements = data["elements"]
        self.top = max(s["level"] for s in self.storeys)

    @staticmethod
    def load(path):
        return BIM(json.load(open(path, encoding="utf-8")))

    def storey_name(self, level):
        for s in self.storeys:
            if s["level"] == level:
                return s["name"]

    def select(self, f):
        els = self.elements
        if f.ifc_class and f.ifc_class != "IfcBuildingStorey":
            els = [e for e in els if e["ifc_class"] == f.ifc_class]
        if f.kind:
            els = [e for e in els if e.get("kind") == f.kind]
        if getattr(f, "container", None):
            rooms = {e["name"] for e in self.elements if e["ifc_class"] == "IfcSpace" and e.get("kind") == f.container}
            els = [e for e in els if e.get("in_space") in rooms]
        if f.slab_type:
            els = [e for e in els if e.get("predefined_type") == f.slab_type]
        if f.storey is not None:
            lv = self.top if f.storey == "TOP" else f.storey
            els = [e for e in els if e["storey"] == lv]
        return els


def run(bim: BIM, f):
    """returns dict(kind=..., ...) consumed by nlg."""
    if f.intent == "UNKNOWN":
        return {"kind": "UNKNOWN"}
    if f.ifc_class == "IfcBuildingStorey":
        names = [s["name"] for s in bim.storeys]
        if f.intent == "COUNT":
            return {"kind": "COUNT", "n": len(names), "frame": f}
        return {"kind": "LIST", "items": names, "frame": f}
    els = bim.select(f)
    if f.intent == "WITHOUT":
        have = {e.get("in_space") for e in bim.elements if e["ifc_class"] == f.target_class}
        return {"kind": "WITHOUT", "items": [e["name"] for e in els if e["name"] not in have], "frame": f}
    if f.intent in ("COUNT_WHERE", "LIST_WHERE"):
        op, val = f.compare
        hit = [(e["name"], e["props"][f.prop]) for e in els if f.prop in e["props"]
               and (e["props"][f.prop] > val if op == ">" else e["props"][f.prop] < val)]
        return {"kind": "WHERE", "items": hit, "count_only": f.intent == "COUNT_WHERE", "frame": f}
    if f.intent == "AVG":
        vals = [e["props"][f.prop] for e in els if f.prop in e["props"]]
        if not vals:
            return {"kind": "EMPTY", "frame": f}
        return {"kind": "AVG", "value": round(sum(vals) / len(vals), 2), "n": len(vals), "frame": f}
    if f.intent == "EXISTS":
        return {"kind": "EXISTS", "n": len(els), "frame": f}
    if f.intent == "COUNT":
        return {"kind": "COUNT", "n": len(els), "frame": f}
    if f.intent == "LIST":
        return {"kind": "LIST", "items": [e["name"] for e in els], "frame": f}
    if f.intent == "LOCATE":
        return {"kind": "LOCATE", "items": [(e["name"], bim.storey_name(e["storey"])) for e in els], "frame": f}
    if f.intent == "MATERIAL":
        return {"kind": "MATERIAL", "items": [(e["name"], e["material"]) for e in els if e.get("material")], "frame": f}
    pr = f.prop
    vals = [(e["name"], e["props"][pr]) for e in els if pr in e["props"]]
    if f.intent == "SUM":
        return {"kind": "SUM", "value": round(sum(v for _, v in vals), 2), "n": len(vals), "frame": f}
    if f.intent == "EXTREMUM":
        if not vals:
            return {"kind": "EMPTY", "frame": f}
        best = (min if f.extremum == "min" else max)(vals, key=lambda x: x[1])
        return {"kind": "EXTREMUM", "name": best[0], "value": best[1], "frame": f}
    if f.intent == "PROPERTY":
        return {"kind": "PROPERTY", "items": vals, "frame": f}
    return {"kind": "UNKNOWN"}
