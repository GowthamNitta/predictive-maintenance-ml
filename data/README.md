# Dataset

Place your original file at `data/predictive_maintenance.csv` (10,000 rows, 10 columns). The source file supplied for the independent study contains these fields:

- UDI, Product ID, Type
- Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]
- Target (0 = normal, 1 = failure), Failure Type

The original report attributes the dataset to Kaggle; the exact listing and redistribution terms have not been confirmed. It is intentionally excluded from the repository ZIP and ignored by Git. Use your locally retained CSV. Do not upload it publicly until its source/license has been checked. Note that browser-based GitHub uploads do not enforce local .gitignore rules.

The model uses only Type and the five sensor measurements. Target is the supervised outcome. UDI, Product ID and Failure Type are excluded. The binary Target is retained unchanged despite 27 mismatches with the descriptive Failure Type field; those labels need source clarification.
