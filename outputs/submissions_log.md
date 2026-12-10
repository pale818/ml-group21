# Kaggle submissions

Kaggle scores are logged only; they are never used to change the design, the features or the model.

**Homework (October 2026):** final submission Version 04, written by `appendix/homework/Homework_Group21_2_Pipeline.ipynb`, section 8.
**Project (December 2026):** final submission `ML_Group_21_Final.csv`, written by `Project_Group21_2_Modelling.ipynb`, section V (table at the end).

| Version | Version | File | What produced it | Expected F1 (forward estimate) | Kaggle public F1 | Date |
|---|---|---|---|---|---|
| 01 | `ML_Group_21_Version01.csv` (copy of `sample_submission.csv`) | baseline (sample file; agrees with Version03 on 90% of rows, so it is not a random guess) | – | 0.77941 | 20 Oct 2026 |
| 02 | `ML_Group_21_Version02.csv` | earlier version of the modelling notebook, preliminary preprocessing (first domain rules), logistic regression (C = 0.1, balanced), 11 features, cutoff 0.35 | 0.765 | 0.77037 | 20 Oct 2026 |
| 03 | `ML_Group_21_Version03.csv` | same notebook after the domain rules of Notebook 1 (mean purchase value recomputed from total and count; all placeholder and negative values blanked), logistic regression (C = 10, balanced), 13 features, cutoff 0.35; differs from 02 on 50 of 986 rows | 0.761 | 0.78640 | 20 Oct 2026 |
| 04 | `ML_Group_21_Version04.csv` | final preprocessing (`build_preprocessor()`: domain rules + `clientes.csv` geography), `appendix/homework/Homework_Group21_2_Pipeline.ipynb` (section 8), logistic regression (C = 10, balanced), 16 features, cutoff 0.35; differs from 03 on 52 of 986 rows | 0.764 | 0.80382 | 21 Oct 2026 |

Public score = 70% of the test rows (about 690). With that many rows, differences of about 0.02 are within chance, so these scores do not rank the versions. The final submission is chosen by validation, not by these scores.

## Project (December 2026)

Selected on Kaggle as the final submission. Submitted as `ML_Group_21_Version05.csv` (the competition's naming rule): a byte-identical copy of `outputs/ML_Group_21_Final.csv`, written by section V.

| Version | File | What produced it | Expected F1 (forward estimate) | Kaggle public F1 | Date |
|---|---|---|---|---|---|
| 05 | `ML_Group_21_Version05.csv` (= `outputs/ML_Group_21_Final.csv`) | `Project_Group21_2_Modelling.ipynb`, section V: same preprocessing and vote as Version 04, logistic regression (C = 100, balanced), 16 features, cutoff 0.35, chosen among five tuned algorithms (section III.5). **Identical to Version 04 on all 986 rows** (the validation score is flat from C = 10 upward). | 0.764 (nested forward estimate, section III.6) | 0.80382 | 8 Dec 2026 |

Version 05 scores the same as Version 04 because its 986 labels are the same; the broader search of the project confirmed the homework's choice.
