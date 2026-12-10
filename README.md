# Dar Al-Itqan Training Institute

A machine-learning project that predicts, **at enrolment time**, which learners are likely to drop a course, so that the training institute can target retention outreach (advisor call, message, payment-plan offer) where it is most worthwhile.

## Problem framing

| Item | Definition |
|---|---|
| **Decision** | Which learners receive proactive retention outreach at enrolment |
| **Target** | `dropped` (1 = left the course, 0 = completed); about 19.5% of enrolments |
| **Prediction unit** | One enrolment (one learner starting one course) |
| **Prediction moment** | The course start date, using only information known then |
| **Data** | 10,000 enrolments, 3,265 learners, Jan 2025 – Jun 2026 |
| **Cost assumptions** | Contact cost 60 SAR; loss per dropout 800 SAR; outreach retains 30% of reached dropouts. A learner is worth flagging when predicted risk is above 0.25 |
| **Excluded columns** | `row_id`, `learner_id`, `certificate_issued`, `learner_drop_rate`, dates (used only for splitting) |

> The cost figures are assumptions. Replace them with real figures in the configuration cell of the notebook.

## Models compared

1. **Majority-class baseline** (equivalent to taking no action)
2. **Logistic Regression with L2 regularisation**
3. **Gradient-boosted trees** (`HistGradientBoostingClassifier`)

A simple rule (`placement_score` below a cut-off chosen on training data) is also evaluated as a second baseline.

## Method

- **Pipeline:** median imputation with a missing-value indicator, scaling and one-hot encoding. Everything is fitted on training rows only.
- **Validation:** chronological forward-chaining with 5 folds, plus a reserved test block (the last 15% of rows) used once. Training rows whose course had not finished before the validated period are removed (purged), because their outcome is not yet known.
- **Leakage audit:** two leaking columns found and removed, with scores measured before and after removal.
- **Threshold:** chosen on out-of-fold validation predictions by maximising expected net saving.
- **Error analysis:** slices by delivery mode, sponsor, branch, course area and missing placement score.
- **Model comparison:** matched rows, 95% cluster-bootstrap confidence interval (resampling by learner), and a predefined minimum worthwhile effect of 5 SAR per enrolment.

## Key results

| | Majority class | Logistic regression | Gradient boosting |
|---|---|---|---|
| PR-AUC (mean ± sd, 5 folds) | 0.193 ± 0.023 | **0.426 ± 0.037** | 0.397 ± 0.031 |
| ROC-AUC (mean ± sd, 5 folds) | 0.500 | **0.751 ± 0.020** | 0.739 ± 0.024 |
| Net saving per 1,000 enrolments, test block (SAR) | 0 | **14,660** | 14,540 |

- **Leakage:** with `certificate_issued` and `learner_drop_rate` included, PR-AUC was about 0.97 (logistic regression). After removing them it was 0.43.
- **Challenger decision:** the difference between gradient boosting and logistic regression on the test block is −0.12 SAR per enrolment (95% CI −1.88 to +1.74), well below the 5 SAR minimum worthwhile effect. **The challenger is not adopted**; logistic regression is kept as the simpler and better-calibrated model.
- **Value against no action:** logistic regression saves +14.7 SAR per enrolment on the test block (95% CI +10.6 to +19.0).
- **Weakest slice:** enrolments with a missing `placement_score` (ROC-AUC 0.65 vs 0.77 when present). A separate model for these rows was tested and made results worse, so it was rejected.

## Repository structure

```
├── ML_Project.ipynb          # full analysis, executed with outputs
├── itqan_completions.csv     # dataset
├── requirements.txt          # pinned environment
└── README.md
```

## How to run

```bash
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute ML_Project.ipynb --output ML_Project_rerun.ipynb
```

The random seed is fixed (`SEED = 42`). In Google Colab, upload `itqan_completions.csv` to the session files and choose Runtime → Run all.

## Responsible use

- **Missed cases:** a learner who will drop gets no support, and the institute loses revenue. Recall is reported per slice so unequal coverage can be spotted.
- **False alarms:** a learner who would have finished is contacted, which wastes advisor time and risks stigma. Flags should trigger **supportive outreach only**, never changes to fees, grades or enrolment.
- **Data minimisation:** only enrolment-time features are used, and `prior_courses` was found to add almost nothing and is a candidate to stop collecting.
- **Causal limit:** the model predicts who is likely to drop, not who would respond to outreach. A pilot with a randomised hold-out group is needed before relying on the savings estimate.

## Limitations

- Single institution and about 18 months of data.
- Dropout rate rises over time, and the models under-predict it on the test block (mean prediction 0.18 vs observed 0.23), so periodic recalibration is needed.
- The test block has about 1,500 enrolments, so confidence intervals are wide.
- Returning learners appear in both training and test data. This matches deployment but means results may not transfer to an entirely new learner population.
- Hyper-parameters were tuned on the same validation folds used to report validation scores (the test block was not used for tuning).
## Links 
- SDAIA Academy: https://github.com/SDAIAAcademy

- Course Resources: https://github.com/SDAIAAcademy/ae-201
