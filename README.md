# CS5202 — Natural Language Processing Laboratory

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%2FGPU-ee4c2c.svg)](https://pytorch.org/)
[![NLTK & spaCy](https://img.shields.io/badge/NLP-NLTK%20%7C%20spaCy%20%7C%20Gensim-09A3D5.svg)](https://spacy.io/)

## University & Course Information
- **University:** RV University, Bengaluru (School of Computer Science and Engineering)
- **Programme:** M.Tech CSE — Semester 1
- **Course:** Natural Language Processing Laboratory (**CS5202**)
- **Academic Year:** 2026–2027
- **Student:** Pola Manoj Kumar

---

## Project Overview
This repository contains reproducible, fully executed Jupyter Notebook implementations, visual outputs, error analyses, and viva documentation for the **CS5202 Natural Language Processing Laboratory**.

Currently implemented and verified experiments:
- **Program 1:** Text Preprocessing using NLTK and spaCy
- **Program 2:** Classical and Distributed Word Representation Techniques
- **Program 3:** Sequence Modelling for Sentiment Classification using LSTM and GRU

*(Additional experiments Programs 4–12 and Part B Mini Project will be added incrementally in separate folders while preserving existing programs.)*

---

## Technologies Used
- **Language & Notebooks:** Python 3.12+, Jupyter Notebook, `nbformat`, `nbclient`
- **Classical & Statistical NLP:** `nltk`, `spacy` (`en_core_web_sm`), `scikit-learn`, `gensim`
- **Deep Learning:** `torch` (PyTorch)
- **Data & Visualization:** `datasets` (Hugging Face), `ucimlrepo`, `pandas`, `numpy`, `matplotlib`, `seaborn`

---

## Repository Structure

```text
CS5202-Natural-Language-Processing-Lab/
├── README.md
├── requirements.txt
├── .gitignore
├── Program_01_Text_Preprocessing/
│   ├── Program_01.ipynb
│   ├── README.md
│   └── outputs/
│       ├── case_study_ham_vs_spam_top20.png
│       ├── nltk_spacy_comparison_sentences.csv
│       ├── pos_distribution.png
│       ├── program01_summary.json
│       └── top20_tokens_first500.png
├── Program_02_Word_Representations/
│   ├── Program_02.ipynb
│   ├── README.md
│   └── outputs/
│       ├── case_study_retrieval.csv
│       ├── confusion_matrices.png
│       ├── program02_summary.json
│       ├── representation_comparison.png
│       └── word2vec_pca.png
└── Program_03_LSTM_GRU_Sentiment/
    ├── Program_03.ipynb
    ├── README.md
    └── outputs/
        ├── confusion_matrices_lstm_gru.png
        ├── custom_review_predictions.csv
        ├── learning_curves.png
        ├── program03_summary.json
        └── review_length_distribution.png
```

---

## Installation Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/manojkumar675/CS5202-Natural-Language-Processing-Lab.git
   cd CS5202-Natural-Language-Processing-Lab
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. **Install dependencies and spaCy English model:**
   ```bash
   pip install -r requirements.txt
   python -m spacy download en_core_web_sm
   ```

---

## Execution Instructions
Launch Jupyter Lab/Notebook or execute any notebook headlessly from its folder:

```bash
jupyter notebook
```
Or run a single notebook end-to-end via `nbconvert`:
```bash
jupyter nbconvert --to notebook --execute --inplace Program_01_Text_Preprocessing/Program_01.ipynb
jupyter nbconvert --to notebook --execute --inplace Program_02_Word_Representations/Program_02.ipynb
jupyter nbconvert --to notebook --execute --inplace Program_03_LSTM_GRU_Sentiment/Program_03.ipynb
```
*(All notebooks run on CPU with deterministic seeds `SEED = 42` and automatically use CUDA GPU if available in Program 3.)*

---

## Dataset Links
| Program | Dataset | Source / Link | Lab Subset Used |
|---|---|---|---|
| Program 1 | UCI SMS Spam Collection | [UCI ML Repository (ID 228)](https://archive.ics.uci.edu/dataset/228/sms+spam+collection) | Full corpus (5,572) for audit; 500 stratified for NLTK vs spaCy |
| Program 2 | AG News | [Hugging Face `fancyzhx/ag_news`](https://huggingface.co/datasets/fancyzhx/ag_news) | 8,000 stratified train / 2,000 stratified test |
| Program 3 | IMDb Movie Reviews | [Stanford AI Lab](https://ai.stanford.edu/~amaas/data/sentiment/) / [HF `stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) | 10,000 train / 2,000 val / 2,000 unseen test |

---

## Program Descriptions & Verified Results Summary

### [Program 1: Text Preprocessing using NLTK and spaCy](./Program_01_Text_Preprocessing/README.md)
- Dual-track privacy-preserving normalization (`<URL>`, `<EMAIL>`, `<PHONE>`), tokenization, stop-word filtering, Porter/Snowball stemming, WordNet & spaCy lemmatization, POS tagging, and NER on the UCI SMS Spam Collection (5,572 messages).
- **Key Findings:** On 500 stratified messages, spaCy reduced tokens by **45.93%** in **1.519s** vs NLTK's **39.18%** in **5.427s**. In the *University SMS Spam Audit*, spam exhibited **342.34×** higher URL prevalence (`14.19%` vs `0.04%`), **23.49×** higher promotional keywords (`55.02%` vs `2.34%`), and **87.15%** urgent CTA prevalence.

### [Program 2: Classical and Distributed Word Representation Techniques](./Program_02_Word_Representations/README.md)
- Compares Bag-of-Words, TF-IDF (unigram + bigram), Word2Vec CBOW, and Word2Vec Skip-gram (`vector_size=100`) on AG News topic classification (`LogisticRegression`) and cosine similarity retrieval.
- **Key Findings:** TF-IDF achieved **0.8820** accuracy (**0.8817** Macro F1) with 99.63% sparsity; Word2Vec Skip-gram achieved **0.8635** accuracy (**0.8632** Macro F1) in just 100 dense dimensions (0.00% sparsity) and outperformed BoW (`0.8560`) and CBOW (`0.8205`). On the 5-snippet retrieval case study, Skip-gram routed **5/5** unseen queries to the right news category vs **3/5** for TF-IDF.

### [Program 3: Sequence Modelling for Sentiment Classification using LSTM and GRU](./Program_03_LSTM_GRU_Sentiment/README.md)
- Negation-preserving cleaning (`n't` → `not`), training-only 15k vocabulary, length-justified padding (`MAX_LEN = 160`), packed Bi-LSTM and Bi-GRU models with dropout, early stopping, and best validation checkpointing on IMDb.
- **Key Findings:** On 2,000 unseen test reviews (CPU), **Bi-GRU** achieved **0.8240** accuracy (**0.8250** F1, **0.9029** ROC-AUC) in **552.39s**, outperforming **Bi-LSTM** (**0.8010** accuracy, **0.7938** F1, **0.8754** ROC-AUC, **698.79s**). Truncated reviews (`>160` tokens) had a **23.14%** Bi-LSTM error rate vs **15.82%** for shorter reviews.

---

## Academic Learning Outcomes
Mapped to CS5202 Course Outcomes:
- **CO1:** Apply text preprocessing pipelines (tokenization, normalization, stemming, lemmatization, POS, NER) and represent text using classical sparse (BoW, TF-IDF) and distributed dense embeddings (Word2Vec CBOW/Skip-gram).
- **CO2:** Implement, train, regularize, and evaluate sequence deep learning models (Bi-LSTM and Bi-GRU) for sentiment classification with proper train/validation/test hygiene, error analysis, and comparative benchmarking.
