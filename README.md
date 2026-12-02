# DL Training Assignment 3

This assignment builds a synthetic support-ticket classifier and compares
two feature representations: TF-IDF n-grams and averaged word vectors.

## Design decisions

- The 600-ticket dataset uses four balanced categories and controlled noise.
- A 75/25 stratified split keeps class proportions reproducible with seed 42.
- TF-IDF uses unigrams and bigrams with English stop-word removal.
- Logistic regression is the shared classifier family for a fair feature comparison.
- GloVe is used when available; otherwise PPMI plus truncated SVD is trained locally,
  with a separate higher-dimensional local embedding for the analogy demonstration.

## Run


Install dependencies:

```powershell
py -3.13 -m pip install -r requirements.txt
```

Run the assignment:

```powershell
py -3.13 "Ass Task3.py"
```

The run prints dataset samples, cleaning/tokenization results, confusion matrix,
top class terms, nearest-word results, and the TF-IDF versus averaged-vector
accuracy comparison. It also writes `tickets_dataset.csv` beside the script.
