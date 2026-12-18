# Original independent study (2025)

**Predictive Maintenance for Industrial Devices Using Machine Learning**

Nitta Gowtham · M.Tech Industrial Engineering and Data Analytics · NIT Jalandhar
Third-semester independent study, August–November 2025. Academic guidance: Dr Rajiv Kumar Garg and Dr Aviral Mishra.

The following numbers are historical results transcribed from the submitted report. They are not recalculated or represented as results from the improved portfolio implementation.

| Model | Train accuracy | Test accuracy | Train ROC-AUC | Test ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic regression | 0.967 | 0.967 | 0.815 | 0.827 |
| Random forest | 1.000 | 0.977 | 1.000 | 0.945 |
| Gradient boosting | 0.986 | 0.978 | 0.982 | 0.972 |

The report's gradient boosting confusion matrix lists TN=2,887, FP=11, FN=56, TP=46 on 3,000 test records. This implies recall 45.10%, precision 80.70%, accuracy 97.77%, F1 57.86%. The original model was selected using test ROC-AUC, so its evaluation is not an independent model-selection estimate.

The original report and presentation remain in the author's possession. This portfolio revision does not replace the submitted academic report or claim that the updated performance was achieved during the original study.

## Changes in the portfolio revision

- Retain the original three model families, while incorporating the raw sensor readings and engineered features into a reproducible pipeline.
- Separate model selection/threshold selection from final test evaluation using five-fold stratified out-of-fold predictions on the training partition.
- Use average precision for model ranking and F2 to tune the failure cutoff; both choices are especially relevant when failures are rare.
- Preserve binary labels as supplied, record label discrepancies, and explicitly exclude IDs and the failure-type field.
- Replace regression-style parity/residual plots with classification curves, confusion matrices and interpretable sensor permutation importance.
