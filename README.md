# ML_Group_21 · Everything & Then Some: predicting repeat purchases

Machine Learning 2026/27, group project: predict whether a customer buys again within 90 days of a
purchase (`repeat_purchase_90d`, binary classification, scored with F1 on Kaggle).

**Group:** Paola Caric · Vanja Cirjak · Nikola Dugandzija · **Kaggle team:** `ML_Group_21`
**Repository:** https://github.com/pale818/ml-group21

## How to run

```bash
conda env create -f environment.yml
conda activate ml_homework
jupyter notebook
```

The project is in two notebooks. Open each one and run Kernel → Restart & Run All, in this order:

1. `Project_Group21_1_Exploration.ipynb` (about 1 minute)
2. `Project_Group21_2_Modelling.ipynb` (about 15 minutes on a laptop)

Each notebook loads the data itself, so each one also runs on its own; Notebook 2 does not read anything
that Notebook 1 writes. All paths are built from the repository root, so nothing needs changing.
`pytest` from the repository root runs the tests of the shared code.

## Structure

```
Project_Group21_1_Exploration.ipynb   NOTEBOOK 1: group member contribution, abstract, I business needs and
                                      assessment approach, II.1 exploration (sections 4-17, ending in the problem log)
Project_Group21_2_Modelling.ipynb     NOTEBOOK 2: II.2 preprocessing, III classification and optimization,
                                      IV open-ended section, V deployment, conclusions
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
  eda_problem_log.csv, eda_problem_log.json                     problem log, written by Notebook 1 (section 17)
  project_feature_selection.csv, project_model_comparison.csv   written by Notebook 2 (section III)
  ML_Group_21_Final.csv          Kaggle submission of the project, written by Notebook 2 (section V)
  ML_Group_21_Version04.csv      homework submission (section V checks the project file against it)
  feature_selection_table.csv, model_comparison.csv             written by the homework notebooks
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
