# Program 5: Fine Tuning BERT for Text Classification

## A. Experiment Overview
- **Program:** Program 5 — Fine Tuning BERT for Text Classification
- **Aim:** To fine-tune a pretrained BERT-family model on a labelled dataset and evaluate task-specific performance.
- **Description:** Fine-tunes `distilbert-base-uncased` on 12 closely related banking helpdesk intents from `PolyAI/banking77`, compares accuracy, macro F1-score, and training time against a `TF-IDF + LogisticRegression` baseline, and analyses confidence scores and closely related intent confusions.

## B. Dataset
- **Dataset Name:** PolyAI BANKING77 (`PolyAI/banking77`)
- **Source:** https://huggingface.co/datasets/PolyAI/banking77 (loaded via `datasets.load_dataset("PolyAI/banking77")`)
- **Details & Subset Used:** 12 related intents covering card payments, cash withdrawals, beneficiary rules, and transfers (`card_payment_fee_charged`, `card_payment_not_recognised`, `declined_card_payment`, `pending_card_payment`, `cash_withdrawal_charge`, `cash_withdrawal_not_recognised`, `declined_cash_withdrawal`, `pending_cash_withdrawal`, `beneficiary_not_allowed`, `cancel_transfer`, `declined_transfer`, `failed_transfer`). Stratified partitions: `1,617` training, `286` validation, and `480` unseen test queries (`40` per intent, `random_state=42`).

## C. Implementation
- **Main Steps:**
  1. Load `PolyAI/banking77`, filter to 12 related intents (capped at 200 examples/intent), and create an 85/15 stratified train/validation split while keeping the test split unseen.
  2. Tokenize queries with `distilbert-base-uncased` (`truncation=True`, `padding="max_length"`, `max_length=48`).
  3. Fine-tune `AutoModelForSequenceClassification` (`num_labels=12`) for 4 epochs using `AdamW` (`lr=3e-5`, `weight_decay=0.01`), linear warmup, gradient clipping, and best validation checkpoint restoration.
  4. Train a `TF-IDF (1-2 gram) + LogisticRegression` baseline on the identical training split and compare accuracy, macro F1, and runtime.
  5. Plot learning curves and the 12-intent confusion matrix, inspect misclassified queries with confidence scores, and test custom banking queries.
- **Libraries & Algorithms:** `transformers` (`AutoTokenizer`, `AutoModelForSequenceClassification`, `get_linear_schedule_with_warmup`), `torch` (`AdamW`), `datasets`, `scikit-learn`, `matplotlib`, `pandas`, `numpy`.

## D. Notebook Contents
- **Notebook:** [`Program_05.ipynb`](./Program_05.ipynb)
- **Outputs:** Intent split summary, epoch-by-epoch train/validation loss and Macro-F1 logs, `TF-IDF` vs `DistilBERT` comparison table, 12-intent classification report, inline learning curves and confusion matrix, misclassified query confidence table (`31 / 480`), and custom helpdesk query predictions.
- **Case Study:** Not applicable as a separate section; includes error inspection on closely related banking intents and custom helpdesk query tests as prescribed in the manual.

## E. How to Run
- **Python Version:** Python 3.10+ (tested on Python 3.12)
- **Dependencies:** `pandas`, `numpy`, `scikit-learn`, `datasets`, `torch`, `transformers`, `matplotlib`
- **Instructions:**
  1. Install requirements from root: `pip install -r ../requirements.txt`
  2. Open and run `Program_05.ipynb` top-to-bottom in Jupyter Notebook or Google Colab (~11.5m on CPU; significantly faster with CUDA GPU).
- **Downloads:** `PolyAI/banking77` and `distilbert-base-uncased` weights/tokenizer download automatically via Hugging Face on first run.

## F. Submission Requirements
1. **Dataset subset used:** State the dataset name (`PolyAI/banking77`), the 12 selected banking intents, and the exact stratified counts: `1,617` training, `286` validation, and `480` unseen test queries (`40` per intent, `random_state=42`).
2. **Code screenshots or executed notebook:** Submit the executed [`Program_05.ipynb`](./Program_05.ipynb) (or screenshots with visible execution counts) showing intent filtering, `distilbert-base-uncased` tokenization (`max_length = 48`), `AdamW` fine-tuning with validation checkpointing, the `TF-IDF + LogisticRegression` baseline, and error/custom query evaluation.
3. **Output and metric screenshots:** Include visible outputs for split counts, epoch training logs (`683.58s`, best val accuracy `0.9441` at epoch `4`), the `TF-IDF` vs `DistilBERT` comparison table (`0.9208` vs `0.9354` test accuracy; `0.9207` vs `0.9343` Macro F1), learning curves, confusion matrix, misclassified query confidences (`31 / 480`), and custom query predictions.
4. **Error analysis:** Discuss closely related intent confusions—such as `declined_transfer` (`0.70` recall) vs `failed_transfer` and low-confidence ambiguous queries (`0.371`–`0.372`) between `card_payment_fee_charged` / `card_payment_not_recognised` or `pending_cash_withdrawal` / `cash_withdrawal_not_recognised`—alongside the compute vs accuracy trade-off against TF-IDF (`683.58s` vs `0.30s`).
5. **Short conclusion:** Summarize the fine-tuned DistilBERT accuracy (`0.9354`), Macro F1 (`0.9343`), and training time (`683.58s`) compared with the TF-IDF baseline (`0.9208`).

## G. Result
Fine-tuned for 4 epochs (`683.58s` on CPU, best validation accuracy `0.9441`), `distilbert-base-uncased` achieved **`0.9354`** accuracy and **`0.9343`** Macro F1 on the `480` unseen BANKING77 test queries across 12 related intents, outperforming the `TF-IDF + LogisticRegression` baseline (**`0.9208`** accuracy, **`0.9207`** Macro F1).
