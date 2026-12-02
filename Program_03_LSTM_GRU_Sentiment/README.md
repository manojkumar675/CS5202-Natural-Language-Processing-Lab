# Program 3: Sequence Modelling for Sentiment Classification using LSTM and GRU

**Course:** CS5202 Natural Language Processing Laboratory  
**University:** RV University, Bengaluru (M.Tech CSE, Semester 1, 2026–2027)  
**Notebook:** [Program_03.ipynb](./Program_03.ipynb)

---

## Aim
To develop sentiment classifiers using Long Short-Term Memory (LSTM) and Gated Recurrent Unit (GRU) networks, train them with negation retention and early stopping, and compare their performance, runtime, generalization, and error modes on movie reviews.

## Problem Statement
**Movie Review Sentiment Monitor:** Classify IMDb movie reviews into Positive or Negative sentiment while retaining negation phrases (`not`, `no`, `never`, `cannot`, `n't` → `not`), evaluating Bi-LSTM and Bi-GRU models trained from scratch on a CPU-friendly stratified subset, inspecting misclassified reviews, and testing custom edge cases (negation, mixed sentiment, sarcasm).

## Software Requirements
- Python 3.12
- `torch` (PyTorch CPU/GPU)
- `datasets` (Hugging Face Datasets)
- `scikit-learn`, `numpy`, `pandas`, `matplotlib`, `seaborn`

## Dataset Source
- **Stanford AI Lab — Large Movie Review Dataset (IMDb):** https://ai.stanford.edu/~amaas/data/sentiment/
- **Hugging Face Access:** `load_dataset("stanfordnlp/imdb")`
- **Stratified Partitions:** 10,000 train / 2,000 validation (from IMDb `train`) and 2,000 unseen test (from IMDb `test`), 50/50 balanced, `random_state=42`.
- **Vocabulary & Sequence Length:** 15,000-token training-only vocabulary (`<PAD>=0`, `<UNK>=1`; test OOV rate: `4.34%`), `MAX_LEN = 160` tokens (training length median = 175, mean = 234.0, p95 = 594).

---

## Actual Execution Results

### 1. Model Comparison on Unseen IMDb Test Split (n = 2,000, CPU)
| Model | Parameters | Best Epoch | Train Time (s) | Avg Epoch (s) | Val Acc | Test Acc | Precision | Recall | F1-Score | ROC-AUC | Gen Gap (Train−Test) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bi-LSTM (`embed=64, hid=64`) | 1,026,689 | 8 | 698.79 | 87.34 | 0.7990 | 0.8010 | 0.8237 | 0.7660 | 0.7938 | 0.8754 | -0.0066 |
| **Bi-GRU** (`embed=64, hid=64`) | 1,010,049 | 7 | **552.39** | **69.05** | **0.8260** | **0.8240** | 0.8202 | **0.8300** | **0.8250** | **0.9029** | 0.0161 |
| TF-IDF + LogReg (Reference) | 15,000 | — | 5.92 | — | 0.8770 | 0.8735 | 0.8616 | 0.8900 | 0.8756 | 0.9482 | 0.0647 |

> **Note:** Checkpoints (`best_lstm.pt`, `best_gru.pt`) are saved locally during execution and excluded from Git via `.gitignore` (`*.pt`). Running `Program_03.ipynb` reproduces them deterministically.

### 2. Custom Review Sanity & Edge-Case Tests
| Custom Review | Category | Bi-LSTM Prob(+) | Bi-LSTM Pred | Bi-GRU Prob(+) | Bi-GRU Pred |
|---|---|---:|---|---:|---|
| *"An extraordinary masterpiece with heartfelt performances and brilliant direction."* | Clear Positive | 0.9593 | Positive | 0.9747 | Positive |
| *"A tedious, poorly written disaster that wasted every ounce of its talented cast."* | Clear Negative | 0.1773 | Negative | 0.1787 | Negative |
| *"The movie was not good at all; the plot made no sense."* | Direct Negation | 0.0831 | Negative | 0.1160 | Negative |
| *"Not bad at all! I actually enjoyed the suspense and witty dialogue."* | Litotes (`not bad`) | 0.0901 | Negative | 0.2805 | Negative |
| *"Stunning visuals and memorable score, though the pacing dragged terribly in the second half."* | Mixed Sentiment | 0.6396 | Positive | 0.7151 | Positive |
| *"Oh brilliant, another two hours of wooden acting and pointless explosions. Truly unforgettable waste."* | Sarcasm + Neg Cues | 0.0327 | Negative | 0.0441 | Negative |
| *"I wanted to love this sequel, yet I could barely stay awake through the climax."* | Contrastive Neg | 0.1217 | Negative | 0.1758 | Negative |
| *"Despite a slow start, the emotional finale completely won me over."* | Contrastive Pos | 0.3212 | Negative | 0.2886 | Negative |

### Generated Outputs (`outputs/`)
- [review_length_distribution.png](./outputs/review_length_distribution.png) — Token length distribution and `MAX_LEN = 160` cutoff
- [learning_curves.png](./outputs/learning_curves.png) — Training & validation loss/accuracy curves for Bi-LSTM and Bi-GRU
- [confusion_matrices_lstm_gru.png](./outputs/confusion_matrices_lstm_gru.png) — Unseen test confusion matrices
- [custom_review_predictions.csv](./outputs/custom_review_predictions.csv) — Custom review probabilities and predictions
- [program03_summary.json](./outputs/program03_summary.json) — Complete metrics, epoch histories, and configuration

---

## Error Analysis & Observations
- **Bi-GRU vs Bi-LSTM:** Bi-GRU converged faster (**69.05s/epoch** vs **87.34s/epoch**, ~21% faster on CPU) and achieved higher test F1 (**0.8250** vs **0.7938**) and ROC-AUC (**0.9029** vs **0.8754**).
- **Truncation Impact:** Test reviews longer than `MAX_LEN = 160` tokens suffered a **23.14%** error rate in Bi-LSTM compared to **15.82%** for reviews ≤ 160 tokens, confirming that truncating long narratives discards late-review verdicts.
- **Litotes & Contrastive Discourse:** While direct negation (*"not good at all"*) was handled accurately, nuanced litotes (*"Not bad at all"*) and contrastive turnarounds (*"Despite a slow start..."*) remained hard for compact from-scratch RNNs trained on 10k examples without pretrained embeddings.
- **RNN vs Classical TF-IDF:** On 10,000 examples without pretrained embeddings, TF-IDF + Logistic Regression (`0.8756` F1) outperformed from-scratch recurrent models (`0.8250` F1) because high-dimensional n-grams immediately access full-review lexical cues without truncation. Pretrained embeddings (GloVe) or transformer fine-tuning (Programs 5+) close this gap.

## Viva Voce Summary
1. **How LSTM Gates Reduce Vanishing Gradients:** An additive cell state ($c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t$) creates a near-linear gradient highway when the forget gate $f_t \approx 1$.
2. **Why Sequence Padding is Required:** Mini-batches require uniform rectangular tensors; `padding_idx=0` and `pack_padded_sequence` prevent `<PAD>` tokens from affecting gradients or hidden states.
3. **Role of an Embedding Layer:** Maps sparse integer token IDs to dense continuous vectors learned via backpropagation.
4. **Why Keep Test Set Unseen:** Prevents vocabulary, hyperparameter, and early-stopping leakage so final metrics measure true generalization.
