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

   The gradient boosting model achieved an average ROC AUC of 0.7767 across five cross-validation folds, with a standard deviation of 0.0225. The test ROC AUC was 0.7875, which was within one standard deviation of the cross-validation result. Figure 2 also showed that standardization had almost no effect on performance, with ROC AUC scores of 0.755 with scaling and 0.756 without scaling. These results helped me understand why evaluating a model across multiple folds provides a more reliable view of its performance.

2. **Class imbalance, preprocessing, and hyperparameter tuning**

   Figure 1 showed that the dataset contained 700 good-risk applicants and 300 bad-risk applicants, so the classes were not evenly distributed. Although the model achieved 75.60% test accuracy, its balanced accuracy was 65.05%, showing that accuracy alone did not fully describe its performance across both classes. Figure 6 showed signs of overfitting, with a training ROC AUC of 99.2% compared with a cross-validation score of 75.6% at 600 training samples. Figure 7 showed that `max_depth = 1` produced the best cross-validation ROC AUC of 0.777. This helped me understand the importance of controlling model complexity when selecting a final model.

3. **Cost-sensitive threshold selection and fairness**

   The project challenge showed that the default probability threshold of 0.50 was not the best choice for the bank's cost structure. Lowering the threshold to 0.30 reduced the total cost from 245 to 136 because incorrectly approving a bad-risk applicant carried five times the cost of rejecting a good-risk applicant. The fairness check showed that 30.4% of good applicants in group A201 were rejected, compared with 0% in group A202. These results showed me that improving prediction costs does not automatically produce fair outcomes. A credit risk model should be evaluated for both its financial impact and its effects on different applicant groups.

## Limitations and next steps

This project helped me understand how machine learning can support credit risk decisions, but there are several limitations to consider. The German Credit dataset contains only 1,000 applicants, which may not represent the full range of people who apply for loans. The data also comes from an older source, so applicant information and lending patterns may differ from those used by banks today.

The gradient boosting model achieved 75.60% test accuracy and a ROC AUC of 0.7875. However, its balanced accuracy was 65.05%, and its recall for the bad-risk class was only 38.7%. This means the model missed many applicants who were actually classified as bad risk. The model also used a limited set of features and focused on tuning one hyperparameter, `max_depth`.

The fairness analysis focused on comparing rejection rates for good applicants in the two foreign-worker groups. Group A201 had a rejection rate of 30.4%, while group A202 had a rate of 0%. This comparison raises concerns about differences in model outcomes, although it does not explain what caused them. Other applicant characteristics may also influence predictions, even when protected attributes are excluded.

With more time on NRP, I would test class weighting to improve bad-risk recall while monitoring ROC AUC and classification cost. I would also test additional models, explore more hyperparameter settings, use a larger and more recent dataset, and examine additional fairness measures. These steps could help me develop a more reliable credit risk model and better understand how its decisions affect different applicants.

## Final Presentation

- [Presentation Slides](Presentation/German_Credit_Risk_Final_Presentation_Revised.pptx)
- [Presentation Recording](Presentation/Final Project Presentation.mp4)

## How to reproduce

Open `Project_12_german_credit_risk.ipynb` on NRP JupyterHub and run all cells (Kernel → Restart & Run All).
