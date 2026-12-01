# Kaggle submissions

Kaggle scores are logged only; they are never used to change the design, the features or the model.

**Final submission (selected on Kaggle): Version 04**, written by Notebook 2, section 8.

| Version | File | What produced it | Expected F1 (forward estimate) | Kaggle public F1 | Date |
|---|---|---|---|---|---|
| 01 | `ML_Group_21_Version01.csv` (copy of `sample_submission.csv`) | baseline (sample file; agrees with Version03 on 90% of rows, so it is not a random guess) | – | 0.77941 | 20 Oct 2026 |
| 02 | `ML_Group_21_Version02.csv` | earlier version of the modelling notebook, preliminary preprocessing (first domain rules), logistic regression (C = 0.1, balanced), 11 features, cutoff 0.35 | 0.765 | 0.77037 | 20 Oct 2026 |
| 03 | `ML_Group_21_Version03.csv` | same notebook after the domain rules of Notebook 1 (mean purchase value recomputed from total and count; all placeholder and negative values blanked), logistic regression (C = 10, balanced), 13 features, cutoff 0.35; differs from 02 on 50 of 986 rows | 0.761 | 0.78640 | 20 Oct 2026 |
| 04 | `ML_Group_21_Version04.csv` | final preprocessing (`build_preprocessor()`: domain rules + `clientes.csv` geography), `notebooks/Homework_Group21_2_Pipeline.ipynb` (section 8), logistic regression (C = 10, balanced), 16 features, cutoff 0.35; differs from 03 on 52 of 986 rows | 0.764 | 0.80382 | 21 Oct 2026 |

Public score = 70% of the test rows (about 690). With that many rows, differences of about 0.02 are within chance, so these scores do not rank the versions. The final submission is chosen by validation, not by these scores.
