# Program 1: Text Preprocessing using NLTK and spaCy

**Course:** CS5202 Natural Language Processing Laboratory  
**University:** RV University, Bengaluru (M.Tech CSE, Semester 1, 2026–2027)  
**Notebook:** [Program_01.ipynb](./Program_01.ipynb)

---

## Aim
To build and evaluate a text preprocessing pipeline that performs tokenization, normalization, stop-word removal, stemming, lemmatization, part-of-speech (POS) tagging, and named entity recognition (NER) using NLTK and spaCy.

## Problem Statement
**SMS Message Cleaning and Entity Audit:** Standardize real SMS messages from the UCI SMS Spam Collection prior to spam analysis, compare NLTK and spaCy tokenization, stemming, lemmatization, POS summaries, and named entity extraction without exposing personally identifiable information (PII), and execute the **University SMS Spam and Service Message Audit** case study.

## Software Requirements
- Python 3.12
- `nltk` (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`, `maxent_ne_chunker_tab`, `words`)
- `spacy` (`en_core_web_sm`)
- `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `seaborn`, `ucimlrepo`

## Dataset Source
- **UCI Machine Learning Repository — SMS Spam Collection:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Complete Corpus:** 5,572 messages (`ham`: 4,825 [86.59%], `spam`: 747 [13.41%])
- **Detailed Comparison Subset:** Stratified 500-message sample (`random_state=42`)

---

## Actual Execution Results

### 1. Corpus Cleaning & Noise Audit (Full Dataset, n = 5,572)
| Metric | Value |
|---|---:|
| Total Messages | 5,572 |
| Average Character Length (Overall / Ham / Spam) | 80.49 / 71.48 / 138.67 |
| Average Word Length | 15.60 |
| Messages with URLs | 108 |
| Messages with HTML Tags / Entities | 315 |
| Messages with Non-ASCII / Special Symbols | 483 |
| Messages with Punctuation | 5,109 |
| Messages with ALL-CAPS Tokens | 932 |
| Messages with Phone-like Digit Strings | 447 |

### 2. NLTK vs spaCy Tokenization & Stop-Word Removal (Stratified Sample, n = 500)
| Library | Total Sentences | Tokens (Before Stopwords) | Tokens (After Stopwords) | Reduction (%) | Avg Tokens/Msg | Time (s) |
|---|---:|---:|---:|---:|---:|---:|
| NLTK | 1,000 | 7,711 | 4,690 | 39.18% | 9.38 | 5.427 |
| spaCy (`en_core_web_sm`) | 1,077 | 7,914 | 4,279 | 45.93% | 8.56 | 1.519 |

### 3. Case Study: University SMS Spam & Service Message Audit (Full Dataset)
| Indicator | Ham (%) | Spam (%) | Spam / Ham Ratio |
|---|---:|---:|---:|
| Contains URL | 0.04% | 14.19% | 342.34× |
| Contains Phone / Shortcode | 0.08% | 59.30% | 715.35× |
| Promotional Keywords (`free`, `win`, `prize`, `claim`, ...) | 2.34% | 55.02% | 23.49× |
| Urgent Action Words (`urgent`, `now`, `call`, `txt`, `stop`, ...) | 15.77% | 87.15% | 5.53× |
| Currency / Cash Indicators (`£`, `$`, `1000`, ...) | 0.52% | 41.23% | 79.58× |

- **Top Cleaned Tokens (Ham):** `get` (305), `ok` (288), `go` (252), `ur` (247), `call` (238), `know` (237), `good` (235), `like` (234), `got` (233), `come` (230)
- **Top Cleaned Tokens (Spam):** `phonetoken` (481), `call` (357), `free` (224), `txt` (161), `ur` (144), `mobile` (127), `text` (124), `stop` (123), `claim` (113), `urltoken` (106)

### Generated Outputs (`outputs/`)
- [pos_distribution.png](./outputs/pos_distribution.png) — NLTK vs spaCy coarse POS distribution (500 messages)
- [top20_tokens_first500.png](./outputs/top20_tokens_first500.png) — Top 20 cleaned tokens in first 500 messages
- [case_study_ham_vs_spam_top20.png](./outputs/case_study_ham_vs_spam_top20.png) — Ham vs Spam top 20 cleaned words
- [nltk_spacy_comparison_sentences.csv](./outputs/nltk_spacy_comparison_sentences.csv) — Side-by-side comparison on 6 test sentences
- [program01_summary.json](./outputs/program01_summary.json) — Complete structured metrics

---

## Error Analysis, Limitations & Observations
- **Abbreviation & Slang Errors:** Tokens like `u`, `ur`, `wkly`, `tkts`, `pls`, `msg`, and `2` are not normalized to standard English lemmas and are often mis-tagged as `PROPN`/`NNP`.
- **Concatenated Noise in NER:** SMS strings lacking spaces around punctuation/currency (e.g., `Calls£1`, `82277.unsub STOP £1`) cause spaCy NER to mislabel spans as `ORG` or `MONEY` (`£1` attached to adjacent words).
- **Placeholder Tokenization:** Angle-bracket placeholders (`<URL>`) split into `<`, `URL`, `>` in spaCy unless registered as special tokenizer rules.
- **Code-Switching:** Non-English/Hinglish tokens (`"Yaar, aaj class cancel ho gayi kya?"`) trigger false-positive `ORG` entities (`Yaar`) in English-only models.
- **Privacy & Ethics:** Raw phone numbers, emails, and `PERSON` entity values were masked/redacted in displays and summaries.

## Viva Voce Summary
1. **Lemmatization vs Stemming:** Lemmatization returns valid dictionary lemmas using vocabulary and POS context (`studies -> study`), whereas stemming heuristically chops suffixes (`studies -> studi`).
2. **Retaining Stop Words:** Crucial for sentiment analysis (`not`, `no`, `never`), QA, machine translation, and sequence models where function words determine polarity or syntax.
3. **Role of POS Tags in Lemmatization:** Disambiguates homographs across parts of speech (e.g., `meeting` as `NOUN` vs `VERB` → `meet`).
4. **Domain NER Errors:** Caused by OOV jargon, irregular capitalization, abbreviations, concatenated tokens, and domain shift from news training corpora.
