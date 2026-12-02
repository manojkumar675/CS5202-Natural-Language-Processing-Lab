# CS5202 — Natural Language Processing Laboratory

- **University:** RV University, Bengaluru (School of Computer Science and Engineering)
- **Programme:** M.Tech CSE — Semester 1
- **Course:** Natural Language Processing (`CS5202`)
- **Academic Year:** 2026–2027
- **Student:** Pola Manoj Kumar

---

## Repository Contents

```text
CS5202-Natural-Language-Processing-Lab/
├── README.md
├── requirements.txt
├── .gitignore
├── Program_01_Text_Preprocessing/
│   └── Program_01.ipynb
├── Program_02_Word_Representations/
│   └── Program_02.ipynb
└── Program_03_LSTM_GRU_Sentiment/
    └── Program_03.ipynb
```

---

## Programs Implemented

1. **Program 1 — Text Preprocessing using NLTK and spaCy** (`Program_01_Text_Preprocessing/Program_01.ipynb`)  
   UCI SMS Spam Collection loading, text cleaning, NLTK vs spaCy tokenization, stop-word removal, Porter stemming, spaCy lemmatization, POS tagging, NER, and token frequency distribution.

2. **Program 2 — Classical and Distributed Word Representation Techniques** (`Program_02_Word_Representations/Program_02.ipynb`)  
   AG News stratified subset preprocessing, Bag-of-Words (`CountVectorizer`), TF-IDF (`TfidfVectorizer`), Word2Vec Skip-gram averaged document vectors, cosine similarity & nearest neighbours, and `LogisticRegression` classification comparison.

3. **Program 3 — Sequence Modelling for Sentiment Classification using GRU** (`Program_03_LSTM_GRU_Sentiment/Program_03.ipynb`)  
   IMDb movie reviews (`10,000` train / `2,000` val / `2,000` test), negation-preserving cleaning, training-only vocabulary, sequence padding, PyTorch Embedding + GRU classifier with dropout and early stopping, learning curves, confusion matrix, error inspection, and custom review testing.

---

## Setup and Execution

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook
```

All notebooks can be opened directly in Jupyter Notebook or Google Colab (`SEED = 42`, CPU-compatible; uses CUDA automatically if available in Program 3).

---

## Dataset Sources
- **Program 1:** [UCI SMS Spam Collection](https://archive.ics.uci.edu/dataset/228/sms+spam+collection)
- **Program 2:** [AG News (`fancyzhx/ag_news`)](https://huggingface.co/datasets/fancyzhx/ag_news)
- **Program 3:** [IMDb Movie Reviews (`stanfordnlp/imdb`)](https://huggingface.co/datasets/stanfordnlp/imdb)
