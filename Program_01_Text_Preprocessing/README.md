# Program 1: Text Preprocessing using NLTK and spaCy

## A. Experiment Overview
- **Program:** Program 1 — Text Preprocessing using NLTK and spaCy
- **Aim:** To build and evaluate a text preprocessing pipeline that performs tokenization, normalization, stop-word removal, stemming, lemmatization, part-of-speech tagging, and named entity recognition.
- **Description:** Standardizes raw SMS text from the UCI SMS Spam Collection, compares NLTK and spaCy tokenization/lemmatization/POS/NER, and conducts a spam-vs-ham keyword audit.

## B. Dataset
- **Dataset Name:** UCI SMS Spam Collection
- **Source:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection (auto-downloaded via UCI ZIP URL in the notebook)
- **Details & Subset Used:** 5,572 labelled English SMS messages (`ham`: 4,825, `spam`: 747; average length 80.49 characters). Full dataset used for cleaning and the case study; stratified 500-message sample (`random_state=42`) used for detailed NLTK vs spaCy comparison.

## C. Implementation
- **Main Steps:**
  1. Load dataset and inspect shape, missing values, class distribution, and sample rows.
  2. Clean and normalize text (URL replacement, punctuation removal, whitespace collapsing, lowercasing).
  3. Tokenize, remove stop words, stem (`PorterStemmer`), and lemmatize (`spaCy` `en_core_web_sm`).
  4. Perform POS tagging, NER, 5-sentence NLTK vs spaCy comparison, and top-20 word frequency analysis.
  5. Complete the **University SMS Spam and Service Message Audit** case study.
- **Libraries & Algorithms:** `nltk` (`word_tokenize`, `stopwords`, `PorterStemmer`, `pos_tag`), `spacy` (`en_core_web_sm`), `pandas`, `numpy`, `scikit-learn`, `re`.

## D. Notebook Contents
- **Notebook:** [`Program_01.ipynb`](./Program_01.ipynb)
- **Outputs:** Dataset summary, cleaned text preview, NLTK vs spaCy token count reduction, 10-message comparison table, 5-sentence POS/lemma/NER comparison, POS/NER frequency counts, and top-20 frequent words.
- **Additional Case Study:** *University SMS Spam and Service Message Audit* — compares top 20 cleaned words and rates of URLs, promotional words, and urgent action words in `ham` vs `spam`.

## E. How to Run
- **Python Version:** Python 3.10+ (tested on Python 3.12)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `nltk`, `spacy`
- **Instructions:**
  1. Install requirements from root: `pip install -r ../requirements.txt`
  2. Download spaCy English model: `python -m spacy download en_core_web_sm` (also auto-handled inside the Setup cell)
  3. Open and run `Program_01.ipynb` top-to-bottom in Jupyter Notebook or Google Colab.
- **Downloads:** NLTK corpora (`punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`), `en_core_web_sm`, and the UCI ZIP archive are fetched automatically with internet access.

## F. Submission Requirements
1. **Dataset subset used:** State the dataset name (UCI SMS Spam Collection), the full corpus count (`5,572` messages: `4,825` ham and `747` spam), and the stratified sample size (`500` messages, `random_state=42`) used for the NLTK vs spaCy comparison, noting that the full corpus was used for cleaning and the case study.
2. **Code screenshots or executed notebook:** Submit the executed [`Program_01.ipynb`](./Program_01.ipynb) (or screenshots with visible execution counts) showing dataset loading, `clean_text()` normalization, NLTK tokenization/stop-word removal/Porter stemming, spaCy tokenization/lemmatization/POS/NER, and the case-study code.
3. **Output screenshots:** Include visible outputs for raw vs cleaned text, NLTK vs spaCy token count reduction (`7,872 -> 4,650` vs `7,831 -> 4,197`), the 10-message preprocessing table, the 5-sentence POS/NER comparison, top 20 frequent words, and the University SMS Spam Audit results (top 20 ham/spam words and URL, promotional, and urgent action percentages).
4. **Error analysis:** Document observations on how punctuation, URLs, and stop words behave after cleaning, and note remaining errors such as Porter stemming producing truncated non-words vs spaCy lemmas, unnormalized SMS slang (`u`, `ur`, `2`, `pls`) tagged as `PROPN`/`NNP`, and noisy NER spans.
5. **Short conclusion:** Summarize in 2–3 sentences what text preprocessing achieved for standardizing noisy SMS data and separating `ham` from `spam` patterns.

## G. Result
On the 500-message stratified sample, stop-word removal reduced NLTK tokens from `7,872` to `4,650` and spaCy tokens from `7,831` to `4,197`, with spaCy producing valid dictionary lemmas. In the case study across all `5,572` messages, `spam` exhibited much higher prevalence of URLs (`14.32%` vs `0.04%`), promotional words (`54.89%` vs `2.32%`), and urgent action words (`87.01%` vs `15.67%`).
