# Magahi Question Answering: Building Information Models + Magahi Literature

Topic: **NLP-Based Query-Answering System for Information Extraction from Building Information Models**,
extended so the same assistant also answers questions about **Magahi literature** (your three corpora and the
1000-question dataset).

## What it does
| Part | Input | Output |
|---|---|---|
| **BIM QA** (`src/qa.py`, nlu/executor/nlg) | Magahi question about a building ("पहिला माला में केतना खिड़की हइ?") | Magahi answer computed from the IFC-like model |
| **Literature QA** (`src/litqa.py`) | the question types of `magahi_qa_1000.json`: fill the blank, next sentence, complete the sentence, word meaning, Hindi->Magahi, grammar FAQ | answer from the corpus / dictionary / FAQ, or a flagged *guess* from a trigram language model |
| **Text search** (`src/textqa.py`) | any other question ("राजा के बेटा के बारे में") | the 3 most relevant passages of the stories/blog (extractive, not generated) |
| **Router** (`src/assistant.py`) | any question | picks the right part automatically (or you choose the mode in the web page) |

BIM question types: count, list, measurement, largest/smallest, which floor, material, total, average,
number filter ("10 वर्ग मीटर से बड़ा कमरा"), yes/no, rooms lacking something, elements inside a room.

## Run (Windows PowerShell, Python 3.14; run each command separately)
    cd "$HOME\Projects\bim_magahi_qa"
    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    .\.venv\Scripts\Activate.ps1
    $env:PYTHONUTF8 = "1"
    python -m src.web                  # loads in ~15 s, opens http://127.0.0.1:8000  (Ctrl+C to stop)

First-time setup: `python -m venv .venv`, activate, `pip install -r requirements.txt`.
Tests:  `python tests\eval.py` (BIM) · `python tests\eval_qa1000.py` (1000-QA benchmark) ·
`python tests\eval_text.py` · `python -m tests.eval_routing`. Rebuild data from the raw files:
`python -m src.build_data --corpus <folder> --qa <magahi_qa_1000.json>` (the data files are already included).

## Data
- `blog_corpus.txt` (~387K tokens, a Magahi e-magazine), `story_corpus.txt` (~59K, folk stories),
  `sangeet_corpus.txt` (~8K, noisy song transcripts)  ->  35,375 ordered sentences (`data/sentences.json`).
- `magahi_qa_1000.json`: 1000 questions generated from that text: 269 fill-blank, 269 next-sentence, 268 completion,
  86 word-meaning, 86 Hindi->Magahi, 22 grammar. Used (a) as the **knowledge base** for the last three types
  (86-word glossary, 79 reverse entries, 22 FAQ) and (b) as the **benchmark**.
- `data/sample_bim.json`: a small synthetic house (2 floors, 54 elements). The building vocabulary
  (`src/lexicon.py`) is hand-made because the corpora contain almost no building words.

## Results (read the caveats)
**BIM questions** (`tests/eval.py`): 54/54 intent and answer. *In-sample*: written and debugged by the same author,
one synthetic building, rule-based. It shows the pipeline works, not that it generalises.

**1000-QA benchmark** (`tests/eval_qa1000.py`), question type recognised: 999/1000.

| Type | n | open-book exact | closed-book (answer sentence removed from corpus *and* language model) |
|---|---|---|---|
| Word meaning | 86 | 100% | dictionary lookup (see note) |
| Hindi -> Magahi | 86 | 100% | dictionary lookup (any listed form accepted) |
| Grammar FAQ | 22 | 100% | FAQ lookup (see note) |
| Fill the blank | 269 | 99.6% | **top-1 16.9%, top-5 30.3%** |
| Next sentence | 269 | 95.9% | not possible without the corpus |
| Complete the sentence | 268 | 98.1% | **exact 1.1%, next word 9.3%, token-F1 0.055** |

How to read this honestly:
- The questions were generated *from this corpus*, so looking the sentence up (open-book) is almost always right.
  That measures retrieval from the data, not understanding of Magahi.
- Word meaning, Hindi->Magahi and FAQ answers come from the same dataset they are scored on, so 100% only means the
  lookup works. Words that are not in the 86-word glossary are answered "not in the dictionary" plus example sentences.
- About 45% of the benchmark sentences occur more than once in the corpus (122/269 blanks, 125/268 completions).
  My first closed-book test removed one copy only and gave inflated numbers (e.g. 46% exact on completion);
  removing *all* copies gives the figures above. The trigram model is weak, its guesses are flagged "अंदाज" (guess).
- Text search (`tests/eval_text.py`): known-item test 81% hit@1 / 98% hit@5 (an easy test: queries use words
  from the target passage); 7 of 8 unrelated queries are rejected. Passages are shown with the matched words so a
  reader can judge relevance.

## Limitations
- Rule-based BIM understanding: unusual phrasings are refused with a polite Magahi message; whole numbers only;
  one condition per question; the sample building has no colour/cost/fire-rating data.
- Magahi lexicon, answer templates and the UI labels were written by an AI, not a native speaker: please have
  a native speaker check them. Floor-name convention: पहिला माला = first floor above ground.
- Closed-book language generation is poor; a neural model fine-tuned on Magahi would be the next step.
- `src/ifc_adapter.py` (real .ifc to JSON) is untested.

## Ideas for the report
1. Compare open-book vs closed-book as the central result (retrieval vs generalisation).
2. Replace the trigram model with a fine-tuned multilingual model and re-run the same benchmark.
3. Collect real Magahi BIM questions from speakers; split train/test properly.
4. Test on real IFC models; add follow-up questions and multi-condition filters.
