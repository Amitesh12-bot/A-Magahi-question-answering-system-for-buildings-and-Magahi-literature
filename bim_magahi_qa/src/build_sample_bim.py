"""Generate a small IFC-like building model (JSON) used for demos and tests.
Real projects can replace it with ifc_adapter.load_ifc('model.ifc')."""
import json, sys

STOREYS = [
    {"id": "ST0", "name": "भूतल", "level": 0, "elevation": 0.0, "height": 3.0},
    {"id": "ST1", "name": "पहिला माला", "level": 1, "elevation": 3.0, "height": 3.0},
]
# (storey, kind, display name, length, width)
SPACES = [
    (0, "बैठक", "बैठक", 5.0, 4.0),
    (0, "रसोईघर", "रसोईघर", 3.0, 3.0),
    (0, "सुतेवला कमरा", "सुतेवला कमरा १", 4.0, 3.5),
    (0, "स्नानघर", "स्नानघर १", 2.0, 2.0),
    (0, "बरामदा", "बरामदा", 5.0, 2.0),
    (1, "सुतेवला कमरा", "सुतेवला कमरा २", 4.5, 4.0),
    (1, "सुतेवला कमरा", "सुतेवला कमरा ३", 4.0, 3.5),
    (1, "स्नानघर", "स्नानघर २", 2.0, 2.2),
    (1, "पूजाघर", "पूजाघर", 2.0, 2.0),
    (1, "भंडारघर", "भंडारघर", 2.5, 2.0),
]
WINDOWS = {"बैठक": 2, "रसोईघर": 1, "सुतेवला कमरा": 2, "स्नानघर": 1, "भंडारघर": 1}


def build():
    els, n = [], 0

    def add(cls, name, storey, props, material, **kw):
        nonlocal n
        n += 1
        d = {"id": f"E{n:03d}", "ifc_class": cls, "name": name, "storey": storey,
             "props": props, "material": material}
        d.update(kw)
        els.append(d)

    for st in (0, 1):
        for i, ln in enumerate((10.0, 7.0, 10.0, 7.0), 1):
            add("IfcWall", f"बाहरी देवाल {i}", st,
                {"Length": ln, "Height": 3.0, "Thickness": 0.23}, "ईंटा", predefined_type="EXTERNAL")
        add("IfcSlab", "फर्श", st, {"Area": 70.0, "Thickness": 0.15}, "कंक्रीट", predefined_type="FLOOR")
    add("IfcSlab", "छत", 1, {"Area": 70.0, "Thickness": 0.15}, "कंक्रीट", predefined_type="ROOF")
    add("IfcStair", "सीढ़ी", 0, {"Height": 3.0, "Width": 1.0}, "कंक्रीट")
    for st, kind, name, ln, wd in SPACES:
        add("IfcSpace", name, st, {"Length": ln, "Width": wd, "Height": 3.0, "Area": round(ln * wd, 2)},
            None, kind=kind)
        add("IfcWall", f"भीतरी देवाल - {name}", st, {"Length": ln, "Height": 3.0, "Thickness": 0.115},
            "ईंटा", predefined_type="INTERNAL", in_space=name)
        w = 1.2 if kind == "बरामदा" else (0.75 if kind == "स्नानघर" else 0.9)
        add("IfcDoor", f"दरवाजा - {name}", st, {"Width": w, "Height": 2.1}, "लकड़ी", in_space=name)
        for k in range(WINDOWS.get(kind, 0)):
            sz = 0.6 if kind == "स्नानघर" else 1.2
            add("IfcWindow", f"खिड़की {k+1} - {name}", st, {"Width": sz, "Height": sz}, "काँच", in_space=name)
    return {"project": "नमूना मकान (Sample Residence)", "storeys": STOREYS, "elements": els}


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "data/sample_bim.json"
    m = build()
    json.dump(m, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(out, len(m["elements"]), "elements")
