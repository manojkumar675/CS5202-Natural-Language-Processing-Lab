# Program 3: Sequence Modelling for Sentiment Classification using GRU

## A. Experiment Overview
- **Program:** Program 3 — Sequence Modelling for Sentiment Classification using GRU
- **Aim:** To develop a sentiment classifier using an LSTM or GRU network and evaluate its performance on a review dataset.
- **Description:** Cleans IMDb movie reviews while retaining sentiment-bearing negations, encodes and pads sequences using a training-only vocabulary, trains a PyTorch Embedding + GRU classifier with dropout and early stopping, and evaluates performance and errors on unseen reviews.

## B. Dataset
- **Dataset Name:** Stanford AI Lab — Large Movie Review Dataset (IMDb)
- **Source:** https://ai.stanford.edu/~amaas/data/sentiment/ (loaded via `datasets.load_dataset("stanfordnlp/imdb")`)
- **Details & Subset Used:** Binary sentiment (`Negative` vs `Positive`). Stratified CPU-friendly partitions: `10,000` training, `2,000` validation (from IMDb `train`), and `2,000` unseen test reviews (from IMDb `test`), `random_state=42`.

## C. Implementation
- **Main Steps:**
  1. Load IMDb, create stratified train/val/test splits, and clean HTML tags while expanding negation contractions (`n't` → `not`).
  2. Build a 10,000-token vocabulary strictly from training data and pad/truncate integer sequences to `MAX_LEN = 160`.
  3. Build `SentimentGRU` (`nn.Embedding(10000, 64)` → `nn.GRU(64, 64)` with masked mean pooling → `Dropout(0.4)` → `Linear(64, 1)`).
  4. Train with `Adam` (`lr=2e-3`) and `BCEWithLogitsLoss`, applying early stopping (`patience=3`) and restoring the best validation checkpoint.
  5. Evaluate test accuracy/precision/recall/F1, plot learning curves and confusion matrix, inspect misclassified reviews, and test custom sentences.
- **Libraries & Algorithms:** `torch` (`nn.Embedding`, `nn.GRU`), `datasets`, `scikit-learn`, `matplotlib`, `numpy`, `pandas`.

## D. Notebook Contents
- **Notebook:** [`Program_03.ipynb`](./Program_03.ipynb)
- **Outputs:** Epoch-by-epoch train/validation loss and accuracy logs, test classification report, inline learning curves and confusion matrix plot, sample misclassified test reviews, and custom review sentiment predictions.
- **Case Study:** Not applicable as a separate section; includes custom positive, negative, negation, and mixed-sentiment review tests as prescribed in the manual.

## E. How to Run
- **Python Version:** Python 3.10+ (tested on Python 3.12)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `datasets`, `torch`, `matplotlib`
- **Instructions:**
  1. Install requirements from root: `pip install -r ../requirements.txt`
  2. Open and run `Program_03.ipynb` top-to-bottom in Jupyter Notebook or Google Colab (runs in ~94s on CPU; automatically uses CUDA if available).
- **Downloads:** `stanfordnlp/imdb` downloads automatically via Hugging Face `datasets`.

## F. Submission Requirements
1. **Dataset subset used:** State the dataset name (Stanford AI Lab IMDb Movie Reviews via `stanfordnlp/imdb`) and the exact stratified partition sizes: `10,000` training, `2,000` validation, and `2,000` unseen test reviews (`random_state=42`, balanced `Negative`/`Positive`).
2. **Code screenshots or executed notebook:** Submit the executed [`Program_03.ipynb`](./Program_03.ipynb) (or screenshots with visible execution counts) showing negation-retaining preprocessing (`n't` → `not`), training-only vocabulary construction (`10,000` tokens), sequence padding (`MAX_LEN = 160`), the `SentimentGRU` model, the early-stopping training loop, and evaluation/custom-review cells.
3. **Output and metric screenshots:** Include visible outputs for the negation-retention check, padded shape `(10000, 160)`, epoch-by-epoch train/validation loss and accuracy logs (`94.03s` CPU runtime, best val accuracy `0.8390`), inline learning curves and confusion matrix, test metrics (`0.8325` accuracy, `0.8194` precision, `0.8530` recall, `0.8359` F1-score), sample misclassified reviews, and custom review predictions.
4. **Error analysis:** Cite examples of correctly classified reviews (including direct negation `"not good at all"` → `0.4524` Negative) and misclassified test reviews, explaining likely causes such as truncation beyond `160` tokens, mixed/contrastive sentiment, sarcasm, and OOV tokens.
5. **Short conclusion:** Summarize the final GRU sentiment classification outcome (`0.8325` accuracy and `0.8359` F1-score on the `2,000` unseen test reviews) and the impact of negation retention and early stopping.

## G. Result
Trained for 8 epochs (`94.03s` on CPU, best validation accuracy `0.8390`), the best GRU checkpoint achieved **`0.8325`** accuracy, **`0.8194`** precision, **`0.8530`** recall, and **`0.8359`** F1-score on the `2,000` unseen test reviews, accurately classifying clear positive/negative and direct negation (`"not good at all"`) test sentences.
