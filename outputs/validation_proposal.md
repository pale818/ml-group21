# Validation and model-choice plan

Author: Nikola · first version 3 Oct 2026 · **decision rule frozen 18 Oct 2026, before the final notebook run**

Implemented in the homework's Notebook 2 (`appendix/homework/Homework_Group21_2_Pipeline.ipynb`, sections 2, 5 and 6) and, for the project, in `Project_Group21.ipynb` (sections I and III); see section 8.

## 1. Assessment strategy

One strategy for the whole homework: **five time-ordered validation folds** (expanding window, 90-day gap), built with `make_time_folds()` in `src/helpers.py`.

1. Modelling rows: the dated rows of `train.csv`. The 65 undated rows are empty apart from the target and IDs, so they cannot be placed in time and are not used.
2. The newest half of the dated rows is cut into five consecutive validation windows of about 640 rows each (Oct 2020 – Feb 2025). Cuts fall on dates, so one purchase day is never split.
3. For each window, the model trains on every row dated more than 90 days before the window starts.
4. Every fitted step (imputer, encoder, scaler, feature selection, model) is refitted on the training part of each fold.
5. After the model is chosen, the same procedure is refitted on all modelling rows and predicts `test.csv` once. Kaggle scores are logged only; they are never used to change the design, the features or the model.
6. Folds are always rebuilt on the final modelling frame (`make_time_folds(data)`), because they hold row positions.

| Fold | Trains on | Validates on | Train rows | Val rows | Val positive rate |
|---|---|---|---|---|---|
| 1 | Jul 2015 – Jul 2020 | Oct 2020 – Jul 2021 | 3,109 | 647 | 60.4% |
| 2 | Jul 2015 – May 2021 | Jul 2021 – Jul 2022 | 3,709 | 646 | 53.7% |
| 3 | Jul 2015 – Apr 2022 | Jul 2022 – Jun 2023 | 4,424 | 644 | 48.4% |
| 4 | Jul 2015 – Mar 2023 | Jun 2023 – Mar 2024 | 5,024 | 633 | 62.2% |
| 5 | Jul 2015 – Dec 2023 | Mar 2024 – Feb 2025 | 5,632 | 665 | 58.5% |

## 2. Why this design

- **Time order.** The lecture (Model Selection and Assessment, data-leakage slide) names *temporal leakage*: "Random splits of time-ordered data let the model see the future. Split by time instead." The project brief describes `test.csv` as later purchase occasions (train ends 15 Feb 2025, test starts 24 May 2025).
- **The 90-day gap.** The label of a purchase is "same customer buys again within 90 days", so a training row from just before a window has a label that depends on purchases inside the window. The gap removes that overlap and roughly copies the 98-day gap between train and test. (A sensitivity check with no gap gives almost the same scores, so the gap is a safeguard rather than a large effect.)
- **Several windows, not one hold-out.** The windows differ a lot: the positive rate ranges from 48% to 62%, and predicting "1" for everyone scores F1 between 0.65 and 0.77. One window would mix model quality with window difficulty.
- **Not stratified.** Stratifying would mix periods, which is the temporal leakage above. We report the positive rate of each fold instead.
- **Not GroupKFold.** Grouping by customer would test unseen customers, but 94.5% of test rows belong to customers already in train (88–93% in our windows). `customer_id` is not a feature.
- **Why not `TimeSeriesSplit`.** It cuts by row position and counts its gap in rows, not days. Cutting on dates with a gap in days follows the label definition directly.

## 3. Metric

F1 for class 1 (the Kaggle metric). In business terms it balances wasted commercial actions (false positives) against missed returning customers (false negatives). Also reported: precision, recall, accuracy, ROC-AUC and the confusion matrix. Reference: "predict 1 for everyone".

## 4. Decision rule (frozen 18 Oct 2026, before the final run)

1. **Candidates:** logistic regression, decision tree, KNN, random forest.
2. **Tuning:** for each model, the hyperparameters **and** the cutoff (0.20 to 0.70 in steps of 0.05) are chosen together by the highest mean validation F1 over the five folds.
3. **Leader:** the model with the highest mean validation F1.
4. **One-standard-error rule** (Hastie, Tibshirani & Friedman, *The Elements of Statistical Learning*, §7.10): for each model, take its fold-by-fold F1 difference to the leader. A model whose mean difference is within one standard error of that difference counts as equally good. The simplest of the equally good models is chosen.
5. **Simplicity order:** logistic regression < decision tree < KNN < random forest. Criterion: how directly the fitted model shows the effect of each feature. Logistic regression gives one signed coefficient per feature; a tree gives readable rules, but small data changes can change its splits; KNN has no explicit model; a random forest averages 300 trees.
6. **Comparison with "predict 1":** reported with one test, the corrected resampled t-test (Nadeau & Bengio, 2003), as in the lecture. It is a description, not a filter: with five folds the test has little power.
7. **Honest estimate:** because steps 2–4 choose on the same folds they score, the reported F1 is optimistic. We also run the whole procedure forward in time: choose on folds 1…k−1, score on fold k, for k = 3, 4, 5. This forward F1 is the number to compare with Kaggle.

*History.* A first version of the rule (written 18 Oct, earlier the same day) used plain paired t-tests at p < 0.05, applied "must beat predict 1" as a filter first, and then treated non-significant differences as ties. On the first run that combination let a 0.05 threshold on five folds exclude the second-best model and pick the weakest one. We replaced it with the standard one-standard-error rule above, before the final pipeline was run. All numbers in the notebook come from the final run under this rule.

## 5. Limitations

- Five folds give a rough estimate of uncertainty; small real differences between models may not show.
- The validation windows end at most about 435 days after their training data, while some test rows are about 600 days later, so drift may be larger on test than in validation.
- Early folds train on less data than the final model.
- The corrected t-test was derived for random resampling; with expanding time windows it is a heuristic.
- Customers that do not appear in the training rows are predicted less well (F1 0.57 against 0.78 for known customers); they are about 10% of the validation rows and 5.5% of test rows.
- History columns grow with calendar time, so several are larger in test than in train (Notebook 1, section 13). Part of this shift already appears in the last validation window, but not all of it.

## 6. Results (rule unchanged throughout)

Final run, 21 Oct 2026, on the group's final preprocessing (`build_preprocessor()`, Notebook 2, section 3: the domain rules of Notebook 1 plus the `clientes.csv` geography):

- Leader and choice: logistic regression (C = 10, balanced, cutoff 0.35; mean validation F1 0.765); KNN and the random forest are within one standard error; the rule picks logistic regression.
- All four models beat "predict 1" (F1 0.722) in all five folds; corrected t-test p between 0.019 and 0.14.
- Forward estimate (choose on earlier folds, score on the next, folds 3–5): F1 0.764, equal to the hindsight score on the same folds.

Earlier runs, same rule and grids, preliminary preprocessing without the `clientes.csv` join: 18 Oct (first domain rules) F1 0.766, forward 0.765; 19 Oct (domain rules of Notebook 1) F1 0.763, forward 0.761. All three runs chose logistic regression, and the differences between them are within one standard error (about 0.014).

## 7. Link with Notebook 1 (added 19 Oct 2026)

The problem log of Notebook 1 proposed two things this plan does differently:

- **Stratified folds.** Not used: a stratified fold needs rows from every period, which is the temporal leakage of section 2. The repeat share of each window is reported instead.
- **Folds grouped by customer.** Not used: 94.5% of test rows belong to customers already in train, so grouped folds would measure a situation that covers 5.5% of test. The notebook reports F1 for new customers separately (section 5, limitations).

Everything else it handed over is applied: the 90-day gap (the target is rebuilt from the customer's next purchase in 99.1% of rows), the domain rules, removal of `document_series` and of the blank rows, and selection of `random_noise` and redundant columns inside the folds.

## 8. Project (November 2026)

`Project_Group21.ipynb` uses the assessment strategy, the metric, the cutoff grid (0.20 to 0.70) and the decision rule of sections 1–4 unchanged. What was extended:

- **Candidates:** five algorithms instead of four: logistic regression, LDA, decision tree, KNN and random forest (the brief asks for at least five covered in class).
- **Simplicity order:** logistic regression < LDA < decision tree < KNN < random forest, by the same criterion as section 4.5. LDA was placed in the order before the project search was run.
- **Implementation:** the search runs with sklearn `GridSearchCV` (Week 5; `cv` = the five folds) instead of our own tuning loop. It uses one F1 scorer per cutoff plus ROC-AUC, so a model is fitted once per fold and scored at every cutoff, and a `memory` cache on the pipeline, so preprocessing and selection are fitted once per fold. The result is identical to the homework code (`src/assessment.py`, still used by the appendix notebooks).
- **Floor and defaults:** "predict 1 for everyone" is computed with `DummyClassifier(strategy="most_frequent")`, and each model is also scored with its default settings, to show what the search adds (Week 6).
- **Name of the forward estimate:** it is a nested cross-validation (Week 5) whose outer folds go forward in time: the inner loop chooses on folds 1…k−1, the outer loop scores fold k.

Result of the project run: logistic regression is both leader and choice (C = 100, balanced, cutoff 0.35; mean validation F1 0.765). LDA, KNN and the random forest are within one standard error. The nested (forward) estimate is 0.764. The test labels are identical to the homework's Version 04.
