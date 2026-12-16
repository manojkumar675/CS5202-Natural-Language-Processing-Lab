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
│   ├── Program_01.ipynb
│   └── README.md
├── Program_02_Word_Representations/
│   ├── Program_02.ipynb
│   └── README.md
├── Program_03_LSTM_GRU_Sentiment/
│   ├── Program_03.ipynb
│   └── README.md
├── Program_04_CNN_Attention_Classification/
│   ├── Program_04.ipynb
│   └── README.md
└── Program_05_BERT_Fine_Tuning/
    ├── Program_05.ipynb
    └── README.md
```

---

## Programs Implemented

1. **Program 1 — Text Preprocessing using NLTK and spaCy**  
   - Notebook: [`Program_01.ipynb`](./Program_01_Text_Preprocessing/Program_01.ipynb) | Guide: [`README.md`](./Program_01_Text_Preprocessing/README.md)  
   - UCI SMS Spam Collection cleaning, NLTK vs spaCy tokenization/stop-word removal/stemming/lemmatization/POS/NER, frequency distribution, and the *University SMS Spam and Service Message Audit* case study.

2. **Program 2 — Classical and Distributed Word Representation Techniques**  
   - Notebook: [`Program_02.ipynb`](./Program_02_Word_Representations/Program_02.ipynb) | Guide: [`README.md`](./Program_02_Word_Representations/README.md)  
   - AG News preprocessing, Bag-of-Words, TF-IDF, Word2Vec Skip-gram, cosine similarity & nearest-neighbour retrieval, `LogisticRegression` comparison, and the *News Routing and Similarity* case study.

3. **Program 3 — Sequence Modelling for Sentiment Classification using GRU**  
   - Notebook: [`Program_03.ipynb`](./Program_03_LSTM_GRU_Sentiment/Program_03.ipynb) | Guide: [`README.md`](./Program_03_LSTM_GRU_Sentiment/README.md)  
   - IMDb movie reviews (`10,000` train / `2,000` val / `2,000` test), negation-retaining cleaning, training-only vocabulary, sequence padding, PyTorch Embedding + GRU with dropout & early stopping, learning curves, confusion matrix, error inspection, and custom review testing.

4. **Program 4 — CNN and Attention Mechanisms for Text Classification**  
   - Notebook: [`Program_04.ipynb`](./Program_04_CNN_Attention_Classification/Program_04.ipynb) | Guide: [`README.md`](./Program_04_CNN_Attention_Classification/README.md)  
   - AG News (`12,000` train / `2,000` val / `2,000` test), multi-kernel `TextCNN` vs `BiGRU + Attention` comparison (accuracy, macro F1, training time, confusion matrices), and token-level attention & n-gram interpretability.

5. **Program 5 — Fine Tuning BERT for Text Classification**  
   - Notebook: [`Program_05.ipynb`](./Program_05_BERT_Fine_Tuning/Program_05.ipynb) | Guide: [`README.md`](./Program_05_BERT_Fine_Tuning/README.md)  
   - `PolyAI/banking77` (`12` related intents: `1,617` train / `286` val / `480` test), `distilbert-base-uncased` fine-tuning with `AdamW` & warmup, comparison with `TF-IDF + LogisticRegression`, confusion matrix, confidence-based error analysis, and custom helpdesk query tests.

---

## Setup and Execution

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
jupyter notebook
```

All notebooks can be opened directly in Jupyter Notebook or Google Colab (`SEED = 42`, CPU-compatible; uses CUDA automatically if available in Programs 3–5).
