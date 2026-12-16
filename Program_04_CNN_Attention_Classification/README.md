# Program 4: CNN and Attention Mechanisms for Text Classification

## A. Experiment Overview
- **Program:** Program 4 — CNN and Attention Mechanisms for Text Classification
- **Aim:** To implement a CNN-based text classifier and study how an attention mechanism highlights informative tokens.
- **Description:** Builds and compares a multi-kernel `TextCNN` classifier and a `BiGRU + Attention` classifier on AG News headlines and descriptions, evaluating macro F1-score, training time, confusion matrices, and token/n-gram interpretability.

## B. Dataset
- **Dataset Name:** AG News (`fancyzhx/ag_news`)
- **Source:** https://huggingface.co/datasets/fancyzhx/ag_news (loaded via `datasets.load_dataset("fancyzhx/ag_news")`)
- **Details & Subset Used:** 4 balanced categories (`World`, `Sports`, `Business`, `Sci/Tech`). Stratified partitions: `12,000` training records, `2,000` validation records (from train split), and `2,000` unseen test records (from test split), `random_state=42`.

## C. Implementation
- **Main Steps:**
  1. Load AG News, clean HTML/URLs/punctuation, build a training-only `15,000`-token vocabulary, and pad sequences to `MAX_LEN = 64` (covering >95% of articles; p95 = 54 tokens).
  2. Build `TextCNN` (`nn.Embedding(15000, 64)` → parallel `Conv1d` with kernels `2, 3, 4` → global max pooling → `Dropout(0.4)` → `Linear`).
  3. Build `AttentionClassifier` (`nn.Embedding(15000, 64)` → bidirectional `GRU(64, 64)` → masked additive attention → context vector → `Dropout(0.4)` → `Linear`).
  4. Train both models with `Adam` (`lr=2e-3`), `CrossEntropyLoss`, and early stopping (`patience=3`), restoring best validation checkpoints.
  5. Compare test accuracy, macro F1-score, training time, and confusion matrices, and visualize top attended tokens and CNN max-pooled n-grams on correct and misclassified samples.
- **Libraries & Algorithms:** `torch` (`nn.Embedding`, `nn.Conv1d`, `nn.GRU`), `datasets`, `scikit-learn`, `matplotlib`, `numpy`, `pandas`.

## D. Notebook Contents
- **Notebook:** [`Program_04.ipynb`](./Program_04.ipynb)
- **Outputs:** Sequence length stats, epoch-by-epoch training/validation logs, `TextCNN` vs `BiGRU + Attention` comparison table, per-class classification reports, inline validation Macro-F1 curves and confusion matrices, and token-attention/n-gram interpretability table and bar charts.
- **Case Study:** Not applicable as a separate section; includes token-level and n-gram interpretability on correct and misclassified breaking-news samples as prescribed in the manual.

## E. How to Run
- **Python Version:** Python 3.10+ (tested on Python 3.12)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `datasets`, `torch`, `matplotlib`
- **Instructions:**
  1. Install requirements from root: `pip install -r ../requirements.txt`
  2. Open and run `Program_04.ipynb` top-to-bottom in Jupyter Notebook or Google Colab (~2m CPU runtime; automatically uses CUDA if available).
- **Downloads:** `fancyzhx/ag_news` downloads automatically via Hugging Face `datasets`.

## F. Submission Requirements
1. **Dataset subset used:** State the dataset name (`fancyzhx/ag_news`), the four categories (`World`, `Sports`, `Business`, `Sci/Tech`), and the stratified partition counts (`12,000` training, `2,000` validation, `2,000` test records, `random_state=42`).
2. **Code screenshots or executed notebook:** Submit the executed [`Program_04.ipynb`](./Program_04.ipynb) (or screenshots with visible execution counts) showing sequence preparation (`MAX_LEN = 64`), `TextCNN`, `AttentionClassifier`, the early-stopping training loop, and the interpretability code.
3. **Output and metric screenshots:** Include visible outputs for training logs (`TextCNN`: `30.63s`; `BiGRU + Attention`: `85.69s`), the model comparison table (`0.8685` vs `0.8770` test accuracy; `0.8681` vs `0.8768` macro F1), validation Macro-F1 curves, confusion matrices, and token-attention bar charts.
4. **Error analysis:** Cite examples of correctly classified (`World` `'darfur region'`, `Sports` `'blue jays'`) and misclassified articles (`Business -> Sci/Tech` on a security software acquisition; `Sports -> World` attending to `flu`/`stomach`), explaining topical overlap and isolated-keyword triggers.
5. **Short conclusion:** Summarize the speed-accuracy trade-off between `TextCNN` and `BiGRU + Attention` and what attention weights and n-grams reveal about classification decisions.

## G. Result
On the `2,000` unseen AG News test records, **`BiGRU + Attention`** achieved **`0.8770`** accuracy and **`0.8768`** Macro F1 (training time `85.69s`, best epoch `7`), outperforming **`TextCNN`** (**`0.8685`** accuracy, **`0.8681`** Macro F1), while `TextCNN` trained nearly `2.8×` faster (`30.63s`). Attention weights and CNN n-grams accurately highlighted category-specific phrases and exposed `Business`/`Sci/Tech` lexical overlap on misclassified items.
