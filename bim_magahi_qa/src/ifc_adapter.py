"""Convert a real .ifc file into the JSON schema used by this project.
UNTESTED in this build (ifcopenshell was not installable offline) - treat as a starting point."""
import json, sys


def load_ifc(path):
    import ifcopenshell
    import ifcopenshell.util.element as U
    m = ifcopenshell.open(path)
    storeys = sorted(m.by_type("IfcBuildingStorey"), key=lambda s: s.Elevation or 0)
    st_json = [{"id": s.GlobalId, "name": s.Name, "level": i, "elevation": s.Elevation or 0.0, "height": 3.0}
               for i, s in enumerate(storeys)]
    level_of = {s.GlobalId: i for i, s in enumerate(storeys)}
    els = []
    for cls in ("IfcWall", "IfcDoor", "IfcWindow", "IfcSlab", "IfcStair", "IfcSpace"):
        for e in m.by_type(cls):
            cont = U.get_container(e)
            lv = level_of.get(cont.GlobalId, 0) if cont is not None and cont.GlobalId in level_of else 0
            props = {}
            for pset in U.get_psets(e).values():
                for k in ("Length", "Width", "Height", "Thickness"):
                    if isinstance(pset.get(k), (int, float)): props[k] = float(pset[k])
                for k in ("NetFloorArea", "GrossFloorArea", "Area"):
                    if isinstance(pset.get(k), (int, float)): props["Area"] = float(pset[k])
            mat = U.get_material(e)
            els.append({"id": e.GlobalId, "ifc_class": cls, "name": e.Name or cls, "storey": lv,
                        "props": props, "material": getattr(mat, "Name", None),
                        "predefined_type": getattr(e, "PredefinedType", None),
                        "kind": getattr(e, "LongName", None)})
    return {"project": path, "storeys": st_json, "elements": els}


if __name__ == "__main__":
    json.dump(load_ifc(sys.argv[1]), open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
