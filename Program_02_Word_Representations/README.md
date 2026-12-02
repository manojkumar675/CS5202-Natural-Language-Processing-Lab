# Program 2: Classical and Distributed Word Representation Techniques

**Course:** CS5202 Natural Language Processing Laboratory  
**University:** RV University, Bengaluru (M.Tech CSE, Semester 1, 2026–2027)  
**Notebook:** [Program_02.ipynb](./Program_02.ipynb)

---

## Aim
To construct Bag-of-Words (BoW) and TF-IDF representations and compare them against distributed Word2Vec (CBOW and Skip-gram) embeddings on cosine similarity, nearest-neighbour retrieval, and downstream topic classification.

## Problem Statement
**News Topic Similarity and Routing:** Automatically group related news descriptions and classify incoming AG News articles into **World**, **Sports**, **Business**, or **Science/Technology** using BoW, TF-IDF, and averaged Word2Vec embeddings with a shared `LogisticRegression` baseline classifier.

## Software Requirements
- Python 3.12
- `datasets` (Hugging Face Datasets)
- `scikit-learn`, `gensim`, `nltk`, `numpy`, `pandas`, `matplotlib`, `seaborn`

## Dataset Source
- **Hugging Face Datasets — AG News:** https://huggingface.co/datasets/fancyzhx/ag_news
- **Lab Subset:** 8,000 stratified training records (2,000/class) and 2,000 stratified test records (500/class), `random_state=42`.

---

## Actual Execution Results

### 1. Classification Comparison (`LogisticRegression(max_iter=1000, random_state=42)`)
| Representation | Dim | Sparsity (%) | Rep Fit (s) | Clf Train (s) | Accuracy | Macro Precision | Macro Recall | Macro F1 | Test OOV Behaviour |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| BoW (`CountVectorizer`) | 5,000 | 99.65% | 0.257 | 0.503 | 0.8560 | 0.8557 | 0.8560 | 0.8558 | 22.47% unigram OOV (5k cap, ignored) |
| TF-IDF (1–2 gram) | 5,000 | 99.63% | 0.925 | 0.626 | **0.8820** | **0.8816** | **0.8820** | **0.8817** | 22.47% unigram OOV (5k cap, ignored) |
| Word2Vec (CBOW avg) | 100 | 0.00% | 1.959 | 0.403 | 0.8205 | 0.8195 | 0.8205 | 0.8197 | 7.92% (`min_count=2`, skipped/zero) |
| Word2Vec (Skip-gram avg) | 100 | 0.00% | 5.435 | 0.230 | 0.8635 | 0.8631 | 0.8635 | 0.8632 | 7.92% (`min_count=2`, skipped/zero) |

- **Word2Vec Vocabulary (`min_count=2`):** 11,944 words.

### 2. Case Study: News Routing and Similarity (1,000 records/category = 4,000 train)
- **Classification on 4,000-sample subset:** Word2Vec Skip-gram achieved **0.8670** accuracy (**0.8667** Macro F1), compared to TF-IDF (**0.8660** / **0.8656**) and BoW (**0.8540** / **0.8537**).
- **5-Snippet Query Retrieval:** Word2Vec Skip-gram routed **5/5** unseen query snippets to the semantically matching category (`Business`, `Sports`, `Sci/Tech`, `World`, `Sci/Tech`), whereas lexical TF-IDF routed **3/5** correctly (matching *"hat-trick"* to a `World` cricket mention and *"emergency"* to a `Sci/Tech` TV article).

### Generated Outputs (`outputs/`)
- [representation_comparison.png](./outputs/representation_comparison.png) — Accuracy, Macro F1, and classifier training time
- [confusion_matrices.png](./outputs/confusion_matrices.png) — BoW vs TF-IDF vs Word2Vec Skip-gram confusion matrices
- [word2vec_pca.png](./outputs/word2vec_pca.png) — 2D PCA projection of topic keywords in Skip-gram space
- [case_study_retrieval.csv](./outputs/case_study_retrieval.csv) — Nearest-neighbour retrieval results for 5 new snippets
- [program02_summary.json](./outputs/program02_summary.json) — Complete structured metrics

---

## Error Analysis & Limitations
- **Top Confusion Pairs (TF-IDF):** `Business → Sci/Tech` (61 errors), `Sci/Tech → Business` (44 errors), and `World → Business` (27 errors), reflecting genuine topical overlap (e.g., tech company earnings, oil/trade news).
- **Averaging Dilution & Polysemy:** Unweighted Word2Vec averaging treats function/background words equally with high-signal keywords and assigns one static vector per word surface form.
- **OOV Handling:** Both sparse vectorizers and word-level Word2Vec discard unseen test tokens (7.92% in Word2Vec; 22.47% unigram rate under the 5,000-feature cap).

## Viva Voce Summary
1. **Why TF-IDF outperforms raw BoW:** Inverse document frequency down-weights ubiquitous corpus words and amplifies rare, category-discriminative terms.
2. **CBOW vs Skip-gram:** CBOW predicts a center word from context (faster), while Skip-gram predicts context from a center word (better embeddings for rarer domain terms).
3. **Document Vectors from Word Vectors:** Computed by averaging (optionally TF-IDF weighting) all in-vocabulary token vectors in a document.
4. **OOV Problem:** Unseen test words absent from the training vocabulary are ignored unless subword (FastText) or BPE/WordPiece models are used.
