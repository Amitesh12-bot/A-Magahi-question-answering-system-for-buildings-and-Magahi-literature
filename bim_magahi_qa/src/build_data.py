"""Build the data files used by the literature QA:
   data/sentences.json     ordered corpus sentences (needed for 'next sentence', blanks, completion)
   data/qa_knowledge.json  glossary (Magahi->Hindi, Hindi->Magahi) and grammar FAQ taken from the 1000-QA dataset
   data/magahi_qa_1000.json  copy of the benchmark
usage: python -m src.build_data --corpus <folder with the 3 corpus txt> --qa <magahi_qa_1000.json>"""
import argparse, json, os, re, shutil, collections
from .preprocess import clean_raw

SPLIT = re.compile(r'(?<=[।?!])')


def sentences_of(path, src):
    t = clean_raw(open(path, encoding='utf-8', errors='replace').read())
    t = re.sub(r'-{3,}', ' ', t).replace('\n', ' ')
    t = re.sub(r'\s+', ' ', t)
    if src == 'sangeet':                                  # songs have no sentence marks: 30-word chunks
        w = t.split()
        return [' '.join(w[i:i + 30]) for i in range(0, len(w), 30)]
    return [p.strip() for p in SPLIT.split(t) if len(p.split()) >= 2]


def quoted(s):
    return re.findall(r'"([^"]+)"', s)


def build_knowledge(items):
    gloss, rev, faq = collections.defaultdict(list), collections.defaultdict(list), []
    for x in items:
        q, a, sec = x['question'], x['answer'], x['section']
        if sec == 'शब्द-अर्थ':
            qs = quoted(q.split('\n')[-1])
            m = re.search(r'अर्थ है:\s*(.+?)[।.]?\s*$', a)
            if qs and m and m.group(1) not in gloss[qs[0]]:
                gloss[qs[0]].append(m.group(1))
        elif sec == 'हिंदी→मगही':
            qs = quoted(q)
            m = re.search(r'मगही में "([^"]+)"', a)
            if qs and m and m.group(1) not in rev[qs[0]]:
                rev[qs[0]].append(m.group(1))
        elif sec == 'व्याकरण':
            faq.append({"q": q, "a": a})
    return {"glossary": gloss, "reverse": rev, "faq": faq}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--corpus', required=True)
    ap.add_argument('--qa', required=True)
    ap.add_argument('--out', default='data')
    a = ap.parse_args()
    S = []
    for src in ('story', 'blog', 'sangeet'):
        p = os.path.join(a.corpus, f'{src}_corpus.txt')
        if os.path.exists(p):
            S += [{"s": src, "t": t} for t in sentences_of(p, src)]
    if not S:
        raise FileNotFoundError(f'no corpus files in {a.corpus}')
    items = json.load(open(a.qa, encoding='utf-8'))
    os.makedirs(a.out, exist_ok=True)
    json.dump(S, open(os.path.join(a.out, 'sentences.json'), 'w', encoding='utf-8'), ensure_ascii=False)
    K = build_knowledge(items)
    json.dump(K, open(os.path.join(a.out, 'qa_knowledge.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    dst = os.path.join(a.out, 'magahi_qa_1000.json')
    if os.path.abspath(a.qa) != os.path.abspath(dst):
        shutil.copy(a.qa, dst)
    print(len(S), 'sentences;', len(K['glossary']), 'glossary words;', len(K['reverse']), 'reverse entries;', len(K['faq']), 'FAQ')


if __name__ == '__main__':
    main()
