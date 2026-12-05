# Model comparison - held-out TEST set

Thresholds tuned on validation to minimise expected cost (FN=5, FP=1); Dummy uses 0.5.

| Model | PR-AUC | ROC-AUC | Recall@P>=0.60 | F1-macro | Recall (churn) | Precision (churn) | Cost/customer | Threshold |
|---|---|---|---|---|---|---|---|---|
| Dummy (prior) | 0.2649 | 0.5 | 0.0 | 0.4237 | 0.0 | 0.0 | 1.3245 | 0.5 |
| Heuristic (contract x tenure) | 0.5143 | 0.791 | 0.45 | 0.6387 | 0.8821 | 0.4237 | 0.474 | 0.13 |
| Logistic regression (balanced) | 0.6401 | 0.8491 | 0.6321 | 0.6744 | 0.9036 | 0.4559 | 0.4134 | 0.375 |
| LightGBM (balanced) **(production)** | 0.6718 | 0.8533 | 0.6964 | 0.6988 | 0.8679 | 0.4831 | 0.421 | 0.4 |
