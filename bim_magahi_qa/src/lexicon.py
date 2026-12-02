"""Magahi <-> BIM/IFC lexicon.

NOTE: the supplied corpora contain almost no building vocabulary, so this lexicon is hand-built
(with spelling variants) and should be reviewed by a native Magahi speaker.
Keys are stored in normalised form (see preprocess.normalize)."""
from .preprocess import normalize

# surface forms -> IFC class
CLASS_WORDS = {
    "IfcDoor": ["दरवाजा", "दरवज्जा", "केवाड़ी", "केवाड़", "किवाड़", "डोर"],
    "IfcWindow": ["खिड़की", "खिरकी", "झरोखा", "विंडो"],
    "IfcWall": ["देवाल", "दिवाल", "दीवार", "भीत"],
    "IfcSlab": ["छत", "फर्श", "छत्त"],
    "IfcStair": ["सीढ़ी", "सीढी", "जीना"],
    "IfcSpace": ["कमरा", "कोठरी", "कमरे"],
    "IfcBuildingStorey": ["माला", "तल्ला", "तल", "मंजिल", "मंज़िल"],
}
# slab sub-types
SLAB_TYPE = {"छत": "ROOF", "छत्त": "ROOF", "फर्श": "FLOOR"}

# specific room kinds (also imply IfcSpace)
SPACE_KINDS = {
    "बैठक": ["बैठक", "बैठकखाना", "बैठकी"],
    "रसोईघर": ["रसोईघर", "रसोई", "भानस घर", "भनसाघर"],
    "सुतेवला कमरा": ["सुतेवला कमरा", "सुते वला कमरा", "सोवेवला कमरा", "सोवे वला कमरा",
                    "शयनकक्ष", "बेडरूम", "सुतेवला कोठरी"],
    "स्नानघर": ["स्नानघर", "नहाइवला घर", "गुसलखाना", "बाथरूम"],
    "बरामदा": ["बरामदा", "बरांडा"],
    "पूजाघर": ["पूजाघर", "पूजा घर", "पूजाकक्ष"],
    "भंडारघर": ["भंडारघर", "भंडार", "स्टोर"],
}

# question / quantity words
COUNT_WORDS = ["केतना", "कतना", "कितना", "कितने", "केतने", "कते", "केतनो"]
WHICH_WORDS = ["कउन", "कौन", "कउची"]
WHERE_WORDS = ["कहाँ", "कहां", "कहा"]
TOTAL_WORDS = ["कुल", "टोटल", "जोड़"]
LIST_WORDS = ["नाम", "गिनाव", "देखाव", "बताव", "सब", "सभे", "सगरो", "सभ"]
MAT_WORDS = ["सामग्री", "मटेरियल", "बनल", "बनावट"]
AVG_WORDS = ["औसत", "एवरेज", "सरासरी"]
NEG_WORDS = ["नञ्", "नइ", "नै", "नहीं", "बिना", "बगैर"]
GT_WORDS = ["ज्यादा", "अधिक", "बेसी", "ज्यादे", "बड़ा", "बड़की", "लंबा", "चौड़ा", "ऊँचा", "मोटा"]
LT_WORDS = ["कम", "छोटा", "छोटकी", "कमती"]
UNIT_WORDS = ["वर्ग", "मीटर", "मी", "मिमी"]

PROP_NOUNS = {
    "Length": ["लंबाई", "लम्बाई"],
    "Width": ["चौड़ाई"],
    "Height": ["ऊँचाई", "उँचाई", "ऊंचाई", "उचाई"],
    "Thickness": ["मोटाई"],
    "Area": ["क्षेत्रफल", "रकबा", "एरिया", "छेत्रफल"],
}
PROP_ADJ = {
    "Length": ["लंबा", "लम्बा", "लंबगर"],
    "Width": ["चौड़ा", "चौड़गर"],
    "Height": ["ऊँचा", "उँचा", "ऊंचा", "ऊँच", "उंच"],
    "Thickness": ["मोटा", "मोट"],
    "Area": ["बड़ा", "बड़की", "बड़गर", "बड़"],
}
MAX_WORDS = ["सबसे"]
MIN_WORDS = ["छोटा", "छोटकी", "छोटगर", "कम", "छोट"]
ORDINALS = {
    0: ["भूतल", "नीचे", "नीचला", "ग्राउंड", "नीचा"],
    1: ["पहिला", "पहिल", "पहला", "पहिलका", "1"],
    2: ["दोसर", "दोसरा", "दूसरा", "दूसर", "दोसरका", "2"],
    3: ["तेसर", "तेसरा", "तीसरा", "तीसर", "तेसरका", "3"],
}
TOP_WORDS = ["ऊपर", "ऊपरका", "ऊपरवला"]

# Magahi names for materials / units / properties used in answers
MATERIAL_MG = {"ईंटा": "ईंटा", "कंक्रीट": "कंक्रीट", "लकड़ी": "लकड़ी", "काँच": "काँच"}
CLASS_NOUN_MG = {
    "IfcDoor": "दरवाजा", "IfcWindow": "खिड़की", "IfcWall": "देवाल", "IfcSlab": "स्लैब",
    "IfcStair": "सीढ़ी", "IfcSpace": "कमरा", "IfcBuildingStorey": "माला",
}
PROP_MG = {"Length": "लंबाई", "Width": "चौड़ाई", "Height": "ऊँचाई", "Thickness": "मोटाई", "Area": "क्षेत्रफल"}
PROP_UNIT = {"Length": "मीटर", "Width": "मीटर", "Height": "मीटर", "Thickness": "मीटर", "Area": "वर्ग मीटर"}


def _inv(d):
    out = {}
    for k, forms in d.items():
        for f in forms:
            out[normalize(f)] = k
    return out


def _set(lst):
    return {normalize(x) for x in lst}


class Lexicon:
    def __init__(self):
        self.cls = _inv(CLASS_WORDS)
        self.kind = _inv(SPACE_KINDS)
        self.pnoun = _inv(PROP_NOUNS)
        self.padj = _inv(PROP_ADJ)
        self.ordinal = _inv({k: v for k, v in ORDINALS.items()})
        self.count, self.which, self.where = _set(COUNT_WORDS), _set(WHICH_WORDS), _set(WHERE_WORDS)
        self.total, self.listw, self.mat = _set(TOTAL_WORDS), _set(LIST_WORDS), _set(MAT_WORDS)
        self.avg, self.neg = _set(AVG_WORDS), _set(NEG_WORDS)
        self.gt, self.lt, self.unit = _set(GT_WORDS), _set(LT_WORDS), _set(UNIT_WORDS)
        self.maxw, self.minw, self.top = _set(MAX_WORDS), _set(MIN_WORDS), _set(TOP_WORDS)
        self.slab_type = {normalize(k): v for k, v in SLAB_TYPE.items()}

    def fuzzy_keys(self):
        """all single-word keys that fuzzy matching may snap to -> (category, value)"""
        keys = {}
        for w, v in self.cls.items(): keys[w] = ("cls", v)
        for w, v in self.kind.items():
            if " " not in w: keys[w] = ("kind", v)
        for w, v in self.pnoun.items(): keys[w] = ("pnoun", v)
        for w, v in self.padj.items(): keys[w] = ("padj", v)
        for w in self.count: keys[w] = ("count", None)
        for w in self.where: keys[w] = ("where", None)
        for w in self.total: keys[w] = ("total", None)
        return keys
