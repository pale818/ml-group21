# ML_Group_21 · Everything & Then Some: predicting repeat purchases

Machine Learning 2026/27, group project: predict whether a customer buys again within 90 days of a
purchase (`repeat_purchase_90d`, binary classification, scored with F1 on Kaggle).

**Group:** Paola Caric · Vanja Cirjak · Nikola Dugandzija · **Kaggle team:** `ML_Group_21`

## How to run

```bash
conda env create -f environment.yml
conda activate ml_homework
jupyter notebook
```

Open `Project_Group21.ipynb` and run Kernel → Restart & Run All (about 4 minutes).
All paths are built from the repository root, so nothing needs changing.
`pytest` from the repository root runs the tests of the shared code.

## Structure

```
Project_Group21.ipynb    THE PROJECT NOTEBOOK: contribution, abstract, I business needs, II exploration and
                         preprocessing, III classification and optimization, IV open-ended section, V deployment
src/
  helpers.py             constants, load_data(), time-ordered validation folds
  preprocessing.py       build_preprocessor(): domain rules, clientes.csv join, log1p, impute/scale/encode
  selection.py           feature-selection vote (filter + RFE + L1, 2 of 3)
  assessment.py          one-standard-error rule and paired comparisons (the homework's tuning code is kept
                         for the appendix notebooks; the project tunes with sklearn GridSearchCV)
  style.py               plot colours
tests/                   pytest tests for src/
data/raw/                train.csv, test.csv, clientes.csv, sample_submission.csv (never edited)
outputs/
  ML_Group_21_Final.csv          Kaggle submission of the project (written by section V)
  project_feature_selection.csv, project_model_comparison.csv   written by section III
  validation_proposal.md         assessment strategy and decision rule
  submissions_log.md             every Kaggle submission and its score
appendix/
  homework/              the two homework notebooks as submitted for the first deliverable
environment.yml          conda environment (pinned versions)
```

## Result in one paragraph

Logistic regression on 16 selected columns, cutoff 0.35: mean validation F1 0.765 on five time-ordered folds
("predict 1 for everyone": 0.722); nested cross-validation forward in time gives 0.764. LDA, KNN and the
random forest are within one standard error. Customer history carries the prediction; 17% of validation
purchases are misclassified by all five algorithms.
