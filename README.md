# Online Shoppers' Purchase Intention

Predicting whether an online shopping session ends in a purchase, with KNN, SVM, Random Forest and XGBoost on an imbalanced dataset (about 15.6% buyers).

The project covers the full workflow: data audit, exploratory analysis, a leakage-free scikit-learn / imbalanced-learn pipeline, feature engineering, scaling and feature-selection studies, class-imbalance handling, hyperparameter tuning with cross-validation, decision-threshold selection, a feature-dependence study and a final evaluation on a held-out test set.

## Results

The tuned **XGBoost** model with a decision threshold of **0.33** was chosen on validation data. On the held-out test set (1,831 sessions, 286 buyers) it reached:

| Metric | Value |
|---|---|
| Buyers found | 218 of 286 (recall 0.762) |
| Precision | 0.643 |
| F1 | 0.698 |
| Average precision (PR-AUC) | 0.765 |
| ROC-AUC | 0.937 |

Main findings:

- **Accuracy is misleading here.** A model that always predicts "no purchase" is 84.4% accurate but finds no buyers, so F1 and average precision are the main metrics.
- **Scaling matters for KNN and SVM, not for trees.** `log1p` followed by standardisation raised validation PR-AUC from 0.406 (no scaling) to 0.611 for KNN. Random Forest and XGBoost were unaffected.
- **Imbalance handling mainly moves the operating point.** Class weights and over-sampling raised recall but did not improve PR-AUC for any model. Tuning the decision threshold did that job.
- **The model depends heavily on one feature.** Without `PageValues`, validation PR-AUC fell from 0.786 to 0.357. Before any deployment, it must be checked that this value is available at prediction time.
- **Business trade-off.** Compared with Random Forest at 0.50, the chosen model flags 61 more non-buyers for a promotion but misses 35 fewer buyers. It is the cheaper option once a missed buyer costs more than about 1.7 times a wasted promotion.

<p align="center">
  <img src="results/fig08_pr_curves.png" width="520" alt="Precision-recall curves of the four models on the test set">
</p>

## Method

- **Data:** 12,330 sessions from the UCI dataset. 125 exact duplicates (all zero-duration bounces) were removed before splitting, leaving 12,205 sessions.
- **Split:** a single stratified 70/15/15 train/validation/test split (seed 507). The exploratory analysis uses the training set only.
- **Pipeline:** engineered features → `ColumnTransformer` (scaling and one-hot encoding) → optional mutual-information selection → optional over-sampling → classifier. Every fitted step is learned inside each training fold, so nothing leaks from validation or test data.
- **Tuning:** `RandomizedSearchCV` with 24 candidates per model, stratified 5-fold CV and average precision as the score. The imbalance setting and the number of selected features are searched together with the hyperparameters.
- **Selection:** the model and threshold were chosen on the validation set. The test set was scored once, after every decision had been made.

## Repository contents

| Path | Contents |
|---|---|
| [`purchase_intention_analysis.ipynb`](purchase_intention_analysis.ipynb) | The executed analysis notebook, organised by step |
| [`report/purchase_intention_report.pdf`](report/purchase_intention_report.pdf) | 10-page report with all tables, figures and discussion |
| [`results/`](results) | Exported metrics (`results.json`), tables (CSV) and figures (PNG) |
| [`scripts/build_report.py`](scripts/build_report.py) | Builds the PDF report from the files in `results/` |
| [`requirements.txt`](requirements.txt) | Library versions used for the run |

## Reproducing the results

```bash
pip install -r requirements.txt
jupyter notebook purchase_intention_analysis.ipynb   # then: Restart Kernel and Run All Cells
python scripts/build_report.py --student "Your Name" --student-id "ID" --instructor "Name" --ta "Name"
```

The notebook downloads the dataset from the UCI repository if `online_shoppers_intention.csv` is not next to it, and writes its outputs to `results/`. The full run takes about 12 minutes on a laptop, most of it in the hyperparameter search. With the listed versions, every number except the timings is reproducible. The report script uses Arial and Consolas when they are installed (Windows) and falls back to standard PDF fonts otherwise.

## Context

Completed as Assignment 1 of ENCS5141 Intelligent Systems Lab at Birzeit University.

## Data

Sakar, C. O., & Kastro, Y. (2018). *Online Shoppers Purchasing Intention Dataset* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5F88Q (licensed under CC BY 4.0).
