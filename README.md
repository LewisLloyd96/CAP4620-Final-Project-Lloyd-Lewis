# CAP 4620 – Final Project 12: German Credit Risk Prediction

## Project Overview

This project uses machine learning to predict credit risk using the Statlog German Credit Data dataset. A Gradient Boosting classifier is trained and evaluated to distinguish between applicants classified as **Good Risk** and **Bad Risk**.

The project explores data preprocessing, model evaluation, cross-validation, hyperparameter tuning, and cost-sensitive decision-making. It also includes a fairness check comparing rejection rates across foreign-worker groups.

## Dataset

- **Dataset:** Statlog German Credit Data
- **Source:** [Jason Brownlee's German Credit Dataset](https://raw.githubusercontent.com/jbrownlee/Datasets/master/german.csv)
- **Features:** 20 original attributes
- **Target:** Credit risk
- **Classes:**
  - 0 – Good Risk
  - 1 – Bad Risk

Categorical variables are encoded for model training. The original dataset is saved in `data/raw_dataset.csv`.

## Model and Evaluation

**Selected model:** Gradient Boosting Classifier

**Selected hyperparameter:** `max_depth = 1`

The model was evaluated using 5-fold cross-validation and a held-out test set. ROC AUC was used as the primary evaluation metric.

### Model Results

| Evaluation Metric | Result |
|---|---:|
| Cross-validation ROC AUC (mean) | 0.7767 |
| Cross-validation ROC AUC (standard deviation) | 0.0225 |
| Test Accuracy | 75.60% |
| Test Balanced Accuracy | 65.05% |
| Test Macro F1 | 66.36% |
| Test ROC AUC | 0.7875 |

The cross-validation ROC AUC was **0.7767 ± 0.0225**, indicating relatively consistent performance across the five folds.

## Visualizations

The project includes 11 figures documenting the data, model evaluation, and cost-sensitive challenge.

| Figure | Description |
|---|---|
| 01 | Class Balance |
| 02 | PCA Scree – Standardized vs. Raw Data |
| 03 | Imputation |
| 04 | 5-Fold Cross-Validation |
| 05 | Model Comparison |
| 06 | Learning Curve |
| 07 | Validation Curve |
| 08 | Confusion Matrix |
| 09 | Per-Class Precision, Recall, and F1 |
| 10 | ROC Curve |
| 11 | Cost-Sensitive Threshold Selection |

### Figures

![Class Balance](figures/fig01_class_balance.png)

![PCA Scree](figures/fig02_pca_scree.png)

![Imputation](figures/fig03_imputation.png)

![5-Fold Cross-Validation](figures/fig04_cv_folds.png)

![Model Comparison](figures/fig05_model_comparison.png)

![Learning Curve](figures/fig06_learning_curve.png)

![Validation Curve](figures/fig07_validation_curve.png)

![Confusion Matrix](figures/fig08_confusion_matrix.png)

![Per-Class Metrics](figures/fig09_per_class_metrics.png)

![ROC Curve](figures/fig10_roc_curve.png)

![Cost-Sensitive Threshold](figures/fig11_cost_curve.png)

## Technical Insights

1. **Cross-validation consistency:** The five-fold cross-validation ROC AUC was 0.7767 with a standard deviation of 0.0225 (Figure 04). This indicates relatively consistent ROC AUC performance across the folds.

2. **Accuracy versus balanced accuracy:** Test accuracy was 75.60%, while balanced accuracy was 65.05% (Figures 08 and 09). This difference suggests that performance is not equally strong across both risk classes, making per-class evaluation important.

3. **Cost-sensitive decisions:** The project evaluates different probability thresholds using a cost function that assigns five times more cost to false negatives than false positives (Figure 11). This demonstrates how the decision threshold can be adjusted to reflect the consequences of credit-risk classification errors.

## Project Challenge: Cost and Fairness

The project extends the classification analysis beyond standard model metrics.

- **Cost-sensitive thresholding:** Evaluates probability thresholds using the cost function `5 × FN + FP`.
- **Threshold selection:** Identifies the threshold that minimizes the calculated total cost.
- **Fairness check:** Compares the rate of good-risk applicants rejected across the two foreign-worker groups.

These analyses demonstrate why a credit-risk model should be evaluated not only by predictive performance, but also by the consequences of its decisions.

## Limitations

- The dataset is relatively small and may not represent all real-world credit applicants.
- Historical credit data can contain biases that affect model predictions.
- Model performance may differ across applicant groups.
- A strong ROC AUC does not guarantee that every classification decision is appropriate.
- The cost function represents an assumed business penalty and may not reflect every lender's actual costs.

## Repository Structure

```text
CAP4620-Final-Project/
│
├── Project_12_german_credit_risk.ipynb
├── README.md
├── data/
│   ├── raw_dataset.csv
│   └── results_summary.csv
│
└── figures/
    ├── fig01_class_balance.png
    ├── fig02_pca_scree.png
    ├── fig03_imputation.png
    ├── fig04_cv_folds.png
    ├── fig05_model_comparison.png
    ├── fig06_learning_curve.png
    ├── fig07_validation_curve.png
    ├── fig08_confusion_matrix.png
    ├── fig09_per_class_metrics.png
    ├── fig10_roc_curve.png
    └── fig11_cost_curve.png
```

## Technologies Used

- Python
- JupyterLab
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Git and GitHub

## Author

Lloyd Lewis Jr.  
Florida A&M University  
CAP 4620 – Computer Science
^E
end
^E

