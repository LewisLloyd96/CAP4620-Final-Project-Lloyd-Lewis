# Final Project 12 · Credit Risk Scoring with Gradient Boosting (and a Fairness Check)

**Student:** Lloyd Lewis Jr · **Course:** CAP 4620 Artificial Intelligence, FAMU · **Ran on:** National Research Platform (NRP) JupyterHub

## Problem

In this project, I use a gradient boosting model to predict whether a bank loan applicant represents a good or bad credit risk based on personal and financial information. The goal is to help banks make more informed lending decisions while examining how the model's predictions may affect different groups of applicants.

## Dataset

This project uses the Statlog German Credit Data from the UCI Machine Learning Repository, originally provided by Professor Hans Hofmann of the University of Hamburg. The dataset contains information about loan applicants, including their financial history, employment, personal status, and credit information. A CSV copy was obtained from Jason Brownlee's Datasets repository on GitHub. The categorical values, such as A11 and A12, are explained in the dataset's `german.names` file.

## Method

I developed a gradient boosting model using Python and the scikit-learn library to classify loan applicants based on their credit risk. Missing values were handled through median imputation, and stratified 5-fold cross-validation was used to evaluate model performance across different data splits. I also used a validation curve to identify a suitable `max_depth` setting before testing the final model on a separate 25% portion of the dataset.

## Results

The gradient boosting model achieved a test accuracy of 75.60% and a ROC AUC of 0.7875. The average ROC AUC across five cross-validation folds was 0.7767, with a standard deviation of 0.0225. The selected maximum tree depth was 1.

| Model | Max Depth | CV ROC AUC (Mean) | CV ROC AUC (Std) | Test Accuracy | Test Balanced Accuracy | Test Macro F1 | Test ROC AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 1 | 0.7767 | 0.0225 | 0.7560 | 0.6505 | 0.6636 | 0.7875 |

## Key figures

### Data and preprocessing

![Class balance](figures/fig01_class_balance.png)

![PCA scree plot](figures/fig02_pca_scree.png)

![Imputation comparison](figures/fig03_imputation.png)

### Model evaluation

![Cross-validation folds](figures/fig04_cv_folds.png)

![Model comparison](figures/fig05_model_comparison.png)

![Learning curve](figures/fig06_learning_curve.png)

![Validation curve](figures/fig07_validation_curve.png)

### Final performance

![Confusion matrix](figures/fig08_confusion_matrix.png)

![Per-class metrics](figures/fig09_per_class_metrics.png)

![ROC curve](figures/fig10_roc_curve.png)

### Project challenge

![Cost-sensitive threshold](figures/fig11_cost_curve.png)

## Technical Insights

1. **Cross-validation and model performance**

   The gradient boosting model achieved an average ROC AUC of 0.7767 across five cross-validation folds, with a standard deviation of 0.0225. The test ROC AUC was 0.7875, which was close to the cross-validation result. This showed that the model performed consistently across the training and test data. I also learned that evaluating a model across multiple folds provides a more reliable view of its performance than relying on one train-test split.

2. **Class imbalance, preprocessing, and hyperparameter tuning**

   The dataset contained 700 good-risk applicants and 300 bad-risk applicants, so the classes were not evenly distributed. Although the model achieved 75.60% test accuracy, its balanced accuracy was 65.05%, showing that accuracy alone did not fully describe its performance across both groups. I used one-hot encoding to represent categorical information and median imputation to handle missing values. After testing different tree depths, `max_depth = 1` was selected for the final model. This showed me how preprocessing and hyperparameter tuning can influence model performance.

3. **Cost-sensitive threshold selection and fairness**

   The challenge showed why a credit risk model should consider the financial impact of incorrect predictions. In this project, incorrectly approving a bad-risk applicant carried five times the cost of rejecting a good-risk applicant. I evaluated different probability thresholds using this cost structure instead of relying only on the default threshold. I also compared the rejection rates of good applicants in the two foreign-worker groups. This fairness check helped me examine whether the model's decisions affected both groups equally. A model with strong overall performance can still raise concerns if its errors or rejection rates differ between groups.

## Limitations and next steps


This project helped me understand how machine learning can support credit risk decisions, but there are several limitations to consider. The German Credit dataset contains only 1,000 applicants, which may not represent the full range of people who apply for loans. The data also comes from an older source, so applicant information and lending patterns may differ from those used by banks today.

The gradient boosting model achieved 75.60% test accuracy and a ROC AUC of 0.7875. However, its balanced accuracy was 65.05%, which shows that the model did not perform equally well across both credit risk classes. This is important because incorrect predictions can affect both banks and applicants. The model also used a limited set of features and only one tuned hyperparameter, `max_depth`.

The fairness analysis focused on comparing rejection rates for good applicants in the two foreign-worker groups. This provides one way to examine differences in model decisions, but it does not cover every factor that could contribute to unfair lending outcomes. Other applicant characteristics may also influence predictions, even when protected attributes are excluded.

With more time, I would test additional models, explore more hyperparameter settings, and evaluate other decision thresholds. I would also use a larger and more recent dataset, examine additional fairness measures, and investigate which features have the greatest influence on predictions. These improvements could help me develop a more reliable credit risk model and better understand how its decisions affect different applicants.
## How to reproduce

Open `Project_12_german_credit_risk.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
