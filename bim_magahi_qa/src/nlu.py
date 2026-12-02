"""Rule + lexicon based Magahi query understanding -> semantic frame.

Frame: intent, ifc_class, kind (room type), storey, prop, extremum, name_hint
Corpus embeddings are used for (a) spelling-variant / typo tolerant matching via
character n-grams, (b) ignoring very frequent corpus words during fuzzy matching."""
import re
from dataclasses import dataclass, field, asdict
from difflib import SequenceMatcher
from typing import Optional
from .preprocess import normalize
from .lexicon import Lexicon

QTOK = re.compile(r'[\u0900-\u0963\u0966-\u097F]+|\d+')


@dataclass
class Frame:
    intent: str = "UNKNOWN"      # COUNT LIST PROPERTY EXTREMUM LOCATE SUM MATERIAL
    ifc_class: Optional[str] = None
    kind: Optional[str] = None
    slab_type: Optional[str] = None
    storey: Optional[object] = None   # int level, or "TOP"
    prop: Optional[str] = None
    extremum: Optional[str] = None    # max | min
    fuzzy: list = field(default_factory=list)   # (surface, snapped, score) diagnostics
    kinds: list = field(default_factory=list)
    classes: list = field(default_factory=list)
    container: Optional[str] = None      # room kind that contains the element ("बैठक में खिड़की")
    containers: list = field(default_factory=list)
    compare: Optional[tuple] = None      # (">" | "<", number)
    target_class: Optional[str] = None   # for WITHOUT: element class the room lacks

    def to_dict(self):
        return asdict(self)


class QueryParser:
    def __init__(self, emb=None, fuzzy_threshold=0.78):
        self.lex = Lexicon()
        self.emb = emb
        self.th = fuzzy_threshold
        self.keys = self.lex.fuzzy_keys()
        self.common = set()
        if emb is not None:      # the 150 most frequent corpus words are function words: never snap them
            self.common = set(emb.itos[:150])
            self.common -= set(self.keys)
            self.key_mat = emb.cv.transform(list(self.keys))
            self.key_list = list(self.keys)

    # -- helpers -----------------------------------------------------------
    def _snap(self, tok):
        if len(tok) < 4 or tok in self.common or tok.isdigit():
            return None
        if self.emb is not None:
            sims = (self.key_mat @ self.emb.cv.transform([tok]).T).toarray().ravel()
            i = int(sims.argmax())
            cand, sc = self.key_list[i], float(sims[i])
            sc = max(sc, SequenceMatcher(None, tok, cand).ratio())
        else:
            cand, sc = max(((k, SequenceMatcher(None, tok, k).ratio()) for k in self.keys), key=lambda x: x[1])
        return (cand, sc) if sc >= self.th else None

    def tokens(self, q):
        q = q.replace('?', ' ').replace('।', ' ').replace(',', ' ')
        return [normalize(t) for t in QTOK.findall(q)]

    # -- main --------------------------------------------------------------
    def parse(self, query: str) -> Frame:
        L, f = self.lex, Frame()
        toks = self.tokens(query)
        # 1. snap unknown tokens to lexicon keys (typos / variant spellings)
        known = set(L.cls) | set(L.kind) | set(L.pnoun) | set(L.padj) | L.count | L.where | L.total \
            | L.which | L.listw | L.mat | L.maxw | L.minw | L.top | set(L.ordinal) | L.avg | L.neg | L.gt | L.lt | L.unit
        for i, t in enumerate(toks):
            if t not in known:
                s = self._snap(t)
                if s:
                    f.fuzzy.append((t, s[0], round(s[1], 2)))
                    toks[i] = s[0]
        joined = ' '.join(toks)
        used = [False] * len(toks)

        # 2. multiword room kinds first (longest match)
        for kform, kind in sorted(L.kind.items(), key=lambda x: -len(x[0])):
            if ' ' in kform and kform in joined:
                f.kind = kind
                for j, t in enumerate(toks):
                    if t in kform.split():
                        used[j] = True
                break
        sing = [(i, t) for i, t in enumerate(toks)]
        has = lambda s: any(t in s for t in toks)

        # 3. single tokens
        ordinal_hit = None
        storey_word = False
        kinds, classes = ([f.kind] if f.kind else []), []
        for i, t in sing:
            if used[i]:
                continue
            if t in L.kind:
                if L.kind[t] not in kinds:
                    kinds.append(L.kind[t])
                f.kind = f.kind or L.kind[t]
            elif t in L.cls:
                c = L.cls[t]
                if c == "IfcBuildingStorey":
                    storey_word = True
                else:
                    if (c, L.slab_type.get(t)) not in classes:
                        classes.append((c, L.slab_type.get(t)))
                    if f.ifc_class is None:
                        f.ifc_class = c
                        if c == "IfcSlab":
                            f.slab_type = L.slab_type.get(t)
            elif t in L.ordinal and ordinal_hit is None:
                ordinal_hit = L.ordinal[t]
            elif t in L.pnoun and f.prop is None:
                f.prop = L.pnoun[t]
            elif t in L.padj and f.prop is None:
                f.prop = L.padj[t]
        if has(L.top):
            f.storey = "TOP"
        elif ordinal_hit is not None:
            f.storey = ordinal_hit
        if f.kind and f.ifc_class in (None, "IfcSpace"):
            f.ifc_class = "IfcSpace"
        # a storey word with no other object is itself the object ("केतना माला हइ")
        asks_storey_of_object = (storey_word and f.storey is None and f.ifc_class is not None)
        if storey_word and f.ifc_class is None:
            f.ifc_class = "IfcBuildingStorey"

        f.kinds = kinds
        f.classes = [c for c in classes if not (kinds and c[0] == 'IfcSpace')]

        # 3b. negation: "कउन कमरा में खिड़की नञ् हइ" -> rooms lacking an element class
        negated = has(L.neg)
        elem_classes = [c for c, _ in classes if c not in ("IfcSpace",)]
        if negated and any(c == "IfcSpace" for c, _ in classes) and elem_classes:
            f.target_class = elem_classes[0]
            f.ifc_class = "IfcSpace"
        # 3c. containment: a room kind next to an element class -> elements *inside* that room
        elif kinds and f.ifc_class not in (None, "IfcSpace", "IfcBuildingStorey"):
            f.containers = list(kinds)
            f.container = kinds[0]
            f.kind, f.kinds = None, []
        # 3d. numeric comparison: "10 वर्ग मीटर से बड़ा"
        for i, t in enumerate(toks):
            if t.isdigit():
                j = i + 1
                while j < len(toks) and toks[j] in L.unit:
                    j += 1
                if j + 1 < len(toks) and toks[j] == normalize("से") and (toks[j + 1] in L.gt or toks[j + 1] in L.lt):
                    f.compare = (">" if toks[j + 1] in L.gt else "<", float(t))
                    if toks[j + 1] in L.padj and f.prop is None:
                        f.prop = L.padj[toks[j + 1]]
                    break
        # 4. intent
        is_max = has(L.maxw)
        is_min = any(t in L.minw for t in toks) and not is_max or (is_max and any(t in L.minw for t in toks))
        if f.target_class:
            f.intent = "WITHOUT"
        elif f.compare and f.ifc_class:
            f.prop = f.prop or {"IfcSpace": "Area", "IfcSlab": "Area", "IfcWall": "Length"}.get(f.ifc_class, "Height")
            f.intent = "COUNT_WHERE" if has(L.count) else "LIST_WHERE"
        elif has(L.avg) and f.ifc_class:
            f.prop = f.prop or {"IfcSpace": "Area", "IfcSlab": "Area", "IfcWall": "Length"}.get(f.ifc_class, "Height")
            f.intent = "AVG"
        elif is_max and f.ifc_class:
            f.intent = "EXTREMUM"
            f.extremum = "min" if any(t in L.minw for t in toks) else "max"
            f.prop = f.prop or {"IfcSpace": "Area", "IfcWall": "Length", "IfcSlab": "Area"}.get(f.ifc_class, "Height")
        elif (has(L.where) or asks_storey_of_object) and f.ifc_class:
            f.intent = "LOCATE"
        elif has(L.mat) and f.ifc_class:
            f.intent = "MATERIAL"
        elif has(L.total) and f.prop and f.ifc_class:
            f.intent = "SUM"
        elif f.prop and f.ifc_class and (has(L.count) or has(L.which) or f.prop):
            f.intent = "PROPERTY"
            if f.ifc_class == "IfcBuildingStorey":
                f.intent = "UNKNOWN"
        elif has(L.count) and f.ifc_class:
            f.intent = "COUNT"
        elif f.ifc_class and (has(L.listw) or has(L.which)):
            f.intent = "LIST"
        elif f.ifc_class and f.ifc_class != "IfcBuildingStorey" and (f.container or f.storey is not None):
            f.intent = "EXISTS"      # yes/no: "बरामदा में खिड़की हइ?"
        return f

    def parse_all(self, query: str):
        """one Frame per object mentioned ("बैठक आउ रसोईघर" -> two frames)."""
        import copy
        f = self.parse(query)
        if f.intent in ("UNKNOWN", "WITHOUT"):
            return [f]
        out = []
        if len(f.containers) > 1:
            for k in f.containers:
                g = copy.copy(f); g.container = k; out.append(g)
        elif len(f.kinds) > 1:
            for k in f.kinds:
                g = copy.copy(f); g.kind = k; g.ifc_class = "IfcSpace"; out.append(g)
        elif not f.kinds and len(f.classes) > 1:
            for c, st in f.classes:
                g = copy.copy(f); g.ifc_class = c; g.slab_type = st; out.append(g)
        return out or [f]
