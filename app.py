"""Streamlit portfolio demo for the verified predictive-maintenance pipeline."""
from pathlib import Path
import json

import joblib
import pandas as pd
import sklearn
import streamlit as st

from features import RAW_FEATURES, SensorFeatures

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(page_title="Predictive Maintenance | Nitta Gowtham", page_icon="⚙️", layout="wide")

@st.cache_resource
def load_bundle():
    # Load only the trusted, repository-owned model; no user uploads.
    return joblib.load(ROOT / "models" / "predictive_maintenance.joblib")

@st.cache_data
def load_results():
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    comparison = pd.read_csv(RESULTS / "model_comparison.csv")
    return summary, comparison

try:
    bundle = load_bundle()
    summary, comparison = load_results()
except (OSError, ValueError, ImportError) as exc:
    st.error(f"Required model or result files could not be loaded: {exc}")
    st.stop()

if bundle["sklearn_version"] != sklearn.__version__:
    st.error("The installed scikit-learn version differs from model training. Please install the pinned requirements.")
    st.stop()

test = summary["test_tuned"]
default = summary["test_default"]
original = {"accuracy": (2887+46)/3000, "recall":46/102, "precision":46/57, "f1":92/159}

st.title("Industrial Predictive Maintenance")
st.markdown("Machine failure classification from operational sensor readings")
st.caption("Nitta Gowtham · M.Tech Industrial Engineering & Data Analytics · NIT Jalandhar")

a, b, c, d = st.columns(4)
a.metric("Test accuracy", f"{test['accuracy']:.2%}")
b.metric("Failure recall", f"{test['recall']:.2%}", f"{(test['recall']-original['recall'])*100:.1f} pp vs original")
c.metric("Failure precision", f"{test['precision']:.2%}")
d.metric("Test ROC-AUC", f"{test['roc_auc']:.4f}")
st.caption(f"Revised study · {summary['selected_model']} · {summary['split']['test_rows']:,} held-out records, {summary['split']['test_failures']} failures.")

predict_tab, performance_tab, methodology_tab = st.tabs(["Live prediction", "Model performance", "Study methodology"])

with predict_tab:
    st.subheader("Machine condition assessment")
    st.write("Adjust the operating conditions to see the trained model's failure classification.")
    left, right = st.columns([1.1, 1], gap="large")
    cases = {
        "Typical operating conditions": ("M", 300.0, 310.0, 1500, 40.0, 80),
        "Elevated load and tool wear": ("L", 300.0, 308.0, 1400, 65.0, 220),
    }
    with left:
        preset = st.radio("Illustrative sensor inputs", list(cases), horizontal=True)
        vals = cases[preset]
        key = str(list(cases).index(preset))
        st.caption("The presets are illustrative inputs, not records from the source dataset.")
        with st.container(border=True):
            typ = st.selectbox("Product type", ["L","M","H"], index=["L","M","H"].index(vals[0]), key=f"type{key}")
            u,v = st.columns(2)
            air = u.number_input("Air temperature (K)", min_value=250.0, max_value=350.0, value=vals[1], step=.1, key=f"air{key}")
            process = v.number_input("Process temperature (K)", min_value=250.0, max_value=360.0, value=vals[2], step=.1, key=f"process{key}")
            rpm = u.number_input("Rotational speed (rpm)", min_value=0, max_value=5000, value=vals[3], step=10, key=f"rpm{key}")
            torque = v.number_input("Torque (Nm)", min_value=0.0, max_value=120.0, value=vals[4], step=.5, key=f"torque{key}")
            wear = st.number_input("Tool wear (min)", min_value=0, max_value=400, value=vals[5], step=5, key=f"wear{key}")
        policy = st.radio("Detection threshold", ["Recall-oriented (study)", "Default (0.50)"], horizontal=True,
                          help="The recall-oriented threshold was selected by maximizing F2 using out-of-fold training scores.")
        cutoff = float(bundle["threshold"]) if policy.startswith("Recall") else .5
    with right:
        frame = pd.DataFrame([[typ, air, process, rpm, torque, wear]], columns=RAW_FEATURES)
        engineered = SensorFeatures().fit_transform(frame)
        score = float(bundle["pipeline"].predict_proba(frame)[0,1])
        failure = score >= cutoff
        with st.container(border=True):
            st.markdown("#### Model assessment")
            if failure:
                st.error("FAILURE FLAG — review operating conditions")
            else:
                st.success("NORMAL FLAG — below detection threshold")
            score_col, cut_col = st.columns(2)
            score_col.metric("Failure score", f"{score:.4f}")
            cut_col.metric("Decision threshold", f"{cutoff:.4f}")
            st.progress(float(max(0,min(1,score))))
            st.caption("Scores range from 0 to 1; flags are raised at or above the selected cutoff. This score is not a calibrated probability.")
        st.markdown("#### Engineered sensor features")
        e1,e2 = st.columns(2)
        e1.metric("Rotational power", f"{engineered['Power [W]'].iloc[0]/1000:.2f} kW")
        e2.metric("Temperature difference", f"{engineered['Temperature difference [K]'].iloc[0]:.1f} K")
        st.caption(f"Wear × torque interaction: {engineered['Wear-torque interaction'].iloc[0]:,.1f} Nm·min")
        st.info("Educational demonstration only. Not a production safety or maintenance decision system.")

with performance_tab:
    st.subheader("Performance on the held-out test partition")
    cols = ["model", "cv_ap", "test_ap", "test_roc_auc", "test_recall_tuned", "test_precision_tuned"]
    displayed = comparison[cols].copy()
    displayed.columns = ["Model", "CV AP", "Test AP", "Test ROC-AUC", "Tuned recall", "Tuned precision"]
    displayed["Tuned recall"] = displayed["Tuned recall"].map(lambda x: f"{x:.2%}")
    displayed["Tuned precision"] = displayed["Tuned precision"].map(lambda x: f"{x:.2%}")
    for col in ["CV AP","Test AP","Test ROC-AUC"]:
        displayed[col] = displayed[col].map(lambda x: f"{x:.4f}")
    st.dataframe(displayed, hide_index=True, width="stretch")
    st.caption("Gradient Boosting was selected using training cross-validation average precision (0.8974), not the test ROC-AUC.")
    l,r = st.columns(2)
    l.image(str(RESULTS / "confusion_matrices.png"), width="stretch")
    r.image(str(RESULTS / "threshold_tradeoff.png"), width="stretch")
    st.write(f"The tuned cutoff detected **{test['tp']} of {summary['split']['test_failures']} failure records**, versus {default['tp']} with the default cutoff. It raised {test['fp']} false alarms and missed {test['fn']} failures.")
    st.image(str(RESULTS / "model_curves.png"), width="stretch")
    l,r = st.columns(2)
    l.image(str(RESULTS / "class_distribution.png"), width="stretch")
    r.image(str(RESULTS / "model_comparison.png"), width="stretch")
    st.image(str(RESULTS / "feature_importance.png"), width="stretch")
    st.caption("Permutation importance is not a causal analysis.")
    st.download_button("Download model evaluation summary (CSV)", data=(RESULTS/"test_metrics.csv").read_bytes(),
                       file_name="test_metrics.csv", mime="text/csv")

with methodology_tab:
    st.subheader("Independent study and portfolio revision")
    st.write("This project builds on the third-semester independent study at NIT Jalandhar (August–November 2025). The revised implementation was developed after the academic study. Original reported results are preserved separately.")
    x,y,z = st.columns(3)
    x.metric("Dataset records", f"{summary['dataset']['rows']:,}")
    y.metric("Failure prevalence", f"{summary['dataset']['failures']/summary['dataset']['rows']:.2%}")
    z.metric("Training cross-validation", "5 folds")
    st.markdown("""
**Evaluation workflow**

1. Validate operational sensor data; exclude identifiers and the failure-type label.
2. Engineer power, temperature difference, and wear–torque interaction within the pipeline.
3. Split records into stratified 70% training and 30% test partitions.
4. Compare Logistic Regression, Random Forest, and Gradient Boosting using out-of-fold training average precision.
5. Tune the classification cutoff for F2, then assess on the reserved test partition.
""")
    historical = pd.DataFrame([
        {"Metric": n, "Original reported study": f"{original[k]:.2%}", "Revised model": f"{test[k]:.2%}"}
        for k,n in [("accuracy","Accuracy"),("precision","Failure precision"),("recall","Failure recall"),("f1","Failure F1")]
    ])
    st.dataframe(historical, hide_index=True, width="stretch")
    st.warning("Limitations: 27 inconsistent labels were retained as provided; this is record-level classification on the study dataset, not an independently validated forecast of when a machine will fail. The reported comparison is descriptive. No raw dataset is included in this app.")
    st.caption("Academic guidance: Dr Rajiv Kumar Garg and Dr Aviral Mishra. Portfolio revision prepared with AI assistance.")

st.divider()
st.caption("Predictive Maintenance ML · Research portfolio · Nitta Gowtham")
