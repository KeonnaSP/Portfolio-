# AI Transparency Companion - German Credit Risk

## Dataset
- **Source:** UCI Machine Learning Repository - Statlog German Credit
- **Samples:** 1,000 (700 good credit, 300 bad credit)
- **Features:** 20 (mix of categorical and numerical)

## Model Performance
| Metric    | Value  |
|-----------|--------|
| ROC-AUC   | 0.8273 |
| F1 Score  | 0.5979 |
| Precision | 0.5577 |
| Recall    | 0.6444 |
| Accuracy  | 0.7400 |

## Explainability Methods
- **SHAP:** Lundberg & Lee (2017) - Model-agnostic feature attribution
- **LIME:** Ribeiro et al. (2016) - Local surrogate explanations

## Model Limitations
- Trained on 1990s German data (may not generalize)
- Cost-sensitive (5:1 penalty for false approvals)
- NOT for production lending decisions

## Fairness Notes
Historical dataset may contain societal biases. Educational use only.