# ML_Group_21 · Repeat Purchase Prediction

Machine Learning (NOVA IMS, 2026/27), homework on the *Everything & Then Some* data:
predict whether a customer buys again within 90 days of a purchase
(`repeat_purchase_90d`, binary classification, scored with F1 on Kaggle).

**Group:** Paola Caric · Vanja Cirjak · Nikola Dugandzija · **Kaggle team:** `ML_Group_21`

## How to run

```bash
conda env create -f environment.yml
conda activate ml_homework
jupyter notebook
```

Open the notebooks in `notebooks/` and run them in order (Kernel → Restart & Run All).
All paths are built from the repository root, so nothing needs changing.
Notebook 1 takes about 10 seconds, Notebook 2 about 3 minutes.
`pytest` from the repository root runs the tests of the shared code.

## Structure

```
notebooks/
  Homework_Group21_1_Exploration.ipynb   1  exploration and the problem log (no data is changed)
  Homework_Group21_2_Pipeline.ipynb      2  assessment strategy, preprocessing, feature selection,
                                            models, test predictions
src/
  helpers.py         constants, load_data(), time-ordered validation folds
  preprocessing.py   build_preprocessor(): domain rules, clientes.csv join, log1p, impute/scale/encode
  selection.py       feature-selection vote (filter + RFE + L1, 2 of 3)
  assessment.py      tuning, one-standard-error rule, paired comparisons, forward estimate
  style.py           plot colours
tests/               pytest tests for src/
data/raw/            train.csv, test.csv, clientes.csv, sample_submission.csv (never edited)
outputs/
  ML_Group_21_Version04.csv   final Kaggle submission (written by Notebook 2, section 8)
  validation_proposal.md      assessment strategy and decision rule, fixed before the final run
  submissions_log.md          every Kaggle submission and its score
  eda_problem_log.*           problem log of Notebook 1 (written by Notebook 1)
  feature_selection_table.csv, model_comparison.csv   written by Notebook 2
environment.yml      conda environment (pinned versions)
```
