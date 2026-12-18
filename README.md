# Predictive Maintenance for Industrial Devices Using Machine Learning

**Nitta Gowtham** · M.Tech, Industrial Engineering and Data Analytics · NIT Jalandhar

A portfolio revision of my third-semester independent study (August–November 2025), developed to classify industrial equipment records as normal or failure using sensor measurements. The revised implementation improves evaluation methodology and prioritizes detecting rare failures.

## Results at a glance

| Metric | Original reported GB | Revised GB, tuned cutoff |
| :--- | ---: | ---: |
| Accuracy | 97.77% | 99.40% |
| Failure precision | 80.70% | 94.68% |
| Failure recall | 45.10% | 87.25% |
| Failure F1 | 57.86% | 90.82% |
| ROC-AUC | 0.972 (reported) | 0.9788 |
| Failure cases missed | 56 | 13 |

The original values are taken from the 2025 study (see [historical results](docs/original_independent_study.md)). Revised values are actual outputs from the updated code, tested on the 3,000-record stratified test partition with 102 failures. The original report used the same nominal 70/30 split, and selected a model using test performance; the comparison is descriptive, not an independent external replication.

![Confusion matrices at the default and tuned cutoff](results/confusion_matrices.png)

## Problem & data

The supplied dataset has 10,000 records: 9,661 normal and 339 failure (3.39%). A classifier that always predicts normal would already attain 96.61% overall accuracy, while detecting zero failures. The goal is therefore to rank and flag likely failures while monitoring false alarms.

The dataset includes product type (L/M/H), air and process temperatures, rotational speed, torque, tool wear, identifiers, and binary Target / Failure Type labels. The binary Target is used unchanged; Failure Type is excluded from inputs to avoid leakage. There are 27 discrepancies between these two label fields, which should be clarified with the original source. The CSV is omitted from the repository until its exact Kaggle origin and redistribution terms can be verified.

## Approach

1. Validate the input sensor schema. Retain raw sensors and engineer rotational power (2π × RPM × torque / 60), process-to-air temperature difference, and tool-wear × torque interaction. Exclude UDI, Product ID and Failure Type.
2. Create a 70/30 stratified split with seed 42. Fit all transformations inside each model pipeline.
3. Compare Logistic Regression, Random Forest and Gradient Boosting using five-fold stratified out-of-fold predictions on the 70% training partition. Use average precision (AP) to select the model.
4. Select each model's score cutoff on the training out-of-fold predictions by maximizing F2 (which weights recall more heavily than precision). Refit on the complete training partition.
5. Evaluate the candidates on the reserved test partition only after selection; compare threshold 0.5 with the chosen threshold. Save the selected pipeline and cutoff together.

## Model comparison

| Model | Training CV AP | Test AP | Test ROC-AUC | Test recall (tuned) | Test precision (tuned) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.4653 | 0.3862 | 0.9204 | 62.75% | 32.65% |
| Random Forest | 0.8755 | 0.8913 | 0.9832 | 87.25% | 84.76% |
| Gradient Boosting (selected) | **0.8974** | **0.9272** | 0.9788 | 87.25% | 94.68% |

Gradient Boosting was selected by the highest training CV AP, not test ROC-AUC. Random Forest's test ROC-AUC is slightly higher, but its tuned precision is lower. The complete numerical outputs are in [test_metrics.csv](results/test_metrics.csv) and [training_cv_metrics.csv](results/training_cv_metrics.csv).

![ROC and precision–recall curves](results/model_curves.png)

### Failure detection trade-off

| Test outcome | Default cutoff 0.5 | CV-tuned cutoff 0.2230 |
| --- | ---: | ---: |
| True negatives | 2,898 | 2,893 |
| False positives | 0 | 5 |
| False negatives | 18 | 13 |
| True positives | 84 | 89 |
| Accuracy | 99.40% | 99.40% |
| Recall | 82.35% | 87.25% |
| Precision | 100.00% | 94.68% |
| F1 | 90.32% | 90.82% |

The tuned model flags five additional failed records in exchange for five false alarms. The cutoff is chosen to favor recall; it is not an optimized maintenance cost policy.

![Failure precision and recall comparison](results/threshold_tradeoff.png)

### Sensor importance

Permutation importance measures how much the selected model's held-out average precision decreases when a raw sensor is shuffled. The engineered features are recomputed after each shuffle, so this assesses the raw input as a whole. This is not causal evidence.

![Permutation importance](results/feature_importance.png)

More outputs: [class distribution](results/class_distribution.png) · [generalization check](results/model_comparison.png) · [machine-readable summary](results/summary.json).

## Reproduce locally (Windows CMD)

Use Python 3.12 (tested on Python 3.12.16). Open the extracted project folder in Windows File Explorer, type `cmd` into the address bar and press Enter.

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
```

Copy your existing `predictive_maintenance.csv` into the `data` folder. Then:

```bat
python train.py
python -m unittest discover -s tests -v
```

Training writes six charts, four CSV tables, a JSON summary and a compressed trained model. The saved model is included so inference can also be tried without the CSV. Only load trusted joblib files; a serialized model may run code on load.

Example prediction (sensor values from a supplied record, not a performance test):

```bat
python predict.py --type M --air-temp 298.1 --process-temp 308.6 --rpm 1551 --torque 42.8 --tool-wear 0
```

The default prediction uses the CV-tuned cutoff; add `--default-cutoff` for 0.5. The output is a classification score, not a calibrated probability, remaining useful life, or predicted time to failure.

## Repository layout

```text
predictive-maintenance/
  README.md
  requirements.txt
  .gitignore
  train.py
  features.py
  predict.py
  data/README.md
  docs/original_independent_study.md
  models/predictive_maintenance.joblib
  results/                    # measured metrics and charts
  tests/test_project.py
```

## Limitations and next steps

- This is a record-level binary classification study, not a time-series prognostic or remaining-useful-life system. The data has no verified forecast horizon, machine-level grouping or event timestamps for prospective validation.
- The random stratified test partition is not a future-period or independent site test. Because the source dataset was also used academically, the new metrics should be treated as an internal benchmark rather than a fresh external validation.
- 27 target/failure-description mismatches remain unresolved; evaluation uses the provided target.
- Scores are not calibrated, and a recall-oriented threshold is not a production maintenance policy. Real deployment would need independent machine data, cost analysis, calibration and monitoring.
- Keep original academic files and raw data private until sharing permissions and dataset terms are confirmed. This portfolio revision was prepared with AI assistance after the original academic study, and is separate from the submitted work.
