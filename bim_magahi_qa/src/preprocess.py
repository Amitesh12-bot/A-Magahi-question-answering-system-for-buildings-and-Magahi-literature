"""Magahi corpus cleaning, normalisation, tokenisation and vocabulary building."""
import re, unicodedata, collections, json, os

DEV = r'\u0900-\u0963\u0966-\u097F'   # Devanagari without danda marks
TOKEN_RE = re.compile(f'[{DEV}]+')
# annotation noise found in the song (ASR style) corpus, e.g. (संगीत), (प्रशंसा), (हँसी)
NOISE_RE = re.compile(r'\((?:संगीत|प्रशंसा|[^)]{1,12})\)')
NUKTA = '\u093c'
CANDRABINDU = '\u0901'
ANUSVARA = '\u0902'
DIGITS = str.maketrans('०१२३४५६७८९', '0123456789')


def normalize(text: str) -> str:
    """Light normalisation so spelling variants of one word collapse."""
    text = unicodedata.normalize('NFD', text).replace(NUKTA, '')
    text = unicodedata.normalize('NFC', text)
    text = text.replace(CANDRABINDU, ANUSVARA)   # आँगन -> आंगन
    text = text.replace('\u200d', '').replace('\u200c', '')
    text = text.replace('ऽ', '')                 # Magahi schwa marker (बतावऽ -> बताव)
    text = text.replace('ी', 'ि').replace('ू', 'ु')  # collapse long/short vowel variation
    text = text.replace('ृ', 'रि')
    return text.translate(DIGITS)


def clean_raw(text: str) -> str:
    return NOISE_RE.sub(' ', text)


def tokenize(text: str):
    return TOKEN_RE.findall(text)


def sentences(text: str):
    for s in re.split(r'[।\n\.?!]+', text):
        t = tokenize(s)
        if len(t) >= 3:
            yield t


def load_corpus(corpus_dir):
    out = {}
    for name in ('blog', 'sangeet', 'story'):
        p = os.path.join(corpus_dir, f'{name}_corpus.txt')
        if os.path.exists(p):
            with open(p, encoding='utf-8', errors='replace') as f:
                out[name] = clean_raw(f.read())
    if not out:
        found = sorted(os.listdir(corpus_dir)) if os.path.isdir(corpus_dir) else 'folder does not exist'
        raise FileNotFoundError(
            f"No corpus files found in '{corpus_dir}'. Expected blog_corpus.txt, sangeet_corpus.txt, "
            f"story_corpus.txt in that folder. Folder contains: {found}")
    print('loaded corpus files:', ', '.join(out))
    return out


def build_vocab(corpus, min_count=3):
    cnt = collections.Counter()
    sents = []
    for name, text in corpus.items():
        for s in sentences(text):
            s = [normalize(w) for w in s]
            sents.append(s)
            cnt.update(s)
    vocab = {w: c for w, c in cnt.items() if c >= min_count}
    return sents, vocab, cnt


def corpus_stats(corpus):
    stats = {}
    for name, text in corpus.items():
        toks = [normalize(w) for w in tokenize(text)]
        stats[name] = {'tokens': len(toks), 'types': len(set(toks)),
                       'sentences': sum(1 for _ in sentences(text))}
    return stats


if __name__ == '__main__':
    import sys
    print(json.dumps(corpus_stats(load_corpus(sys.argv[1])), ensure_ascii=False, indent=2))
