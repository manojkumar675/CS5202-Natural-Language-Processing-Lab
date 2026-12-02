# Program 2: Classical and Distributed Word Representation Techniques

## A. Experiment Overview
- **Program:** Program 2 — Classical and Distributed Word Representation Techniques
- **Aim:** To construct Bag-of-Words and TF-IDF representations and compare them with Word2Vec embeddings for similarity and downstream classification.
- **Description:** Represents AG News descriptions with BoW, TF-IDF, and averaged Word2Vec Skip-gram vectors, evaluates semantic similarity and nearest-neighbour retrieval, and compares all three representations using `LogisticRegression`.

## B. Dataset
- **Dataset Name:** AG News (`fancyzhx/ag_news`)
- **Source:** https://huggingface.co/datasets/fancyzhx/ag_news (loaded via `datasets.load_dataset("fancyzhx/ag_news")`)
- **Details & Subset Used:** 4 balanced news categories (`World`, `Sports`, `Business`, `Sci/Tech`). Stratified subset of `8,000` training records and `2,000` test records (`random_state=42`).

## C. Implementation
- **Main Steps:**
  1. Load AG News, draw stratified 8k/2k splits, and clean text.
  2. Fit `CountVectorizer` (BoW) and `TfidfVectorizer` (unigrams + bigrams) on training data only; inspect shapes, sparsity, and top TF-IDF terms.
  3. Train `Word2Vec` Skip-gram (`vector_size=100`, `min_count=2`, `epochs=10`) and average token vectors into document embeddings.
  4. Inspect word nearest neighbours and query-to-corpus cosine similarity across TF-IDF and Word2Vec.
  5. Train `LogisticRegression` on BoW, TF-IDF, and Word2Vec and compare accuracy, Macro F1, dimensionality, sparsity, runtime, and OOV rate.
  6. Complete the **News Routing and Similarity** case study.
- **Libraries & Algorithms:** `datasets`, `scikit-learn` (`CountVectorizer`, `TfidfVectorizer`, `LogisticRegression`, `cosine_similarity`), `gensim` (`Word2Vec`), `pandas`, `numpy`.

## D. Notebook Contents
- **Notebook:** [`Program_02.ipynb`](./Program_02.ipynb)
- **Outputs:** Sparse matrix statistics, Word2Vec vocabulary & nearest neighbours, query retrieval matches, TF-IDF classification report, and full comparison table across BoW, TF-IDF, and Word2Vec.
- **Additional Case Study:** *News Routing and Similarity* — selects 1,000 records per category (4,000 total), compares BoW vs TF-IDF with `LogisticRegression`, and retrieves the most similar training article for 5 new news snippets.

## E. How to Run
- **Python Version:** Python 3.10+ (tested on Python 3.12)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `datasets`, `gensim`
- **Instructions:**
  1. Install requirements from root: `pip install -r ../requirements.txt`
  2. Open and run `Program_02.ipynb` top-to-bottom in Jupyter Notebook or Google Colab.
- **Downloads:** `fancyzhx/ag_news` downloads automatically via Hugging Face `datasets`.

## F. Submission Requirements
1. **Dataset subset used:** State the dataset name (`fancyzhx/ag_news`), its four news categories (`World`, `Sports`, `Business`, `Sci/Tech`), the stratified split counts (`8,000` training and `2,000` test records, `random_state=42`), and the `1,000` records per category (`4,000` total) used in the News Routing and Similarity case study.
2. **Code screenshots or executed notebook:** Submit the executed [`Program_02.ipynb`](./Program_02.ipynb) (or screenshots with visible execution counts) showing data cleaning, `CountVectorizer` (BoW), `TfidfVectorizer` (1–2 grams), `Word2Vec` Skip-gram training and averaged document vectors, cosine similarity retrieval, `LogisticRegression` evaluation, and the case-study code.
3. **Output and metric screenshots:** Include visible outputs for matrix shapes and sparsity (`8000 × 5000`, `~99.6%` sparse), Word2Vec vocabulary (`13,561`) and OOV rate (`5.83%`), nearest neighbours (`nasa`, `market`, `olympic`), query retrieval matches, the TF-IDF classification report, the representation comparison table (`0.8525` vs `0.8825` vs `0.8545` accuracy), and the 5-snippet case-study retrieval table.
4. **Error analysis:** Compare the representations and their limitations—sparse high-dimensional BoW/TF-IDF ignoring `23.49%` OOV tokens (at the `5,000`-feature cap) versus `100`-dimensional dense Word2Vec embeddings diluting key terms via unweighted averaging, as well as frequent confusion between `Business` and `Sci/Tech` articles.
5. **Short conclusion:** Summarize which representation performed best (`TF-IDF` with `0.8825` accuracy and `0.8820` Macro F1 on the main split, and `0.8690` accuracy on the 4k case study) alongside Word2Vec's `0.8545` accuracy and semantic similarity results.

## G. Result
Using `LogisticRegression` on the 2,000-record test set, TF-IDF achieved **`0.8825`** accuracy (**`0.8820`** Macro F1) with `99.63%` sparsity, outperforming Word2Vec Skip-gram (**`0.8545`** accuracy in `100` dense dimensions) and BoW (**`0.8525`** accuracy). In the 4,000-record case study, TF-IDF achieved `0.8690` accuracy vs BoW `0.8545` and retrieved top-matching training articles for 5 unseen snippets.
