"""Reproducible binary classification benchmark with training-only model/threshold selection."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, fbeta_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from features import RAW_FEATURES, NUMERIC_FEATURES, SensorFeatures, validate_features

ROOT = Path(__file__).resolve().parent
SEED = 42

def build_pipeline(model):
    prep = ColumnTransformer([
        ("numeric", StandardScaler(), NUMERIC_FEATURES),
        ("type", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Type"]),
    ])
    return Pipeline([("features", SensorFeatures()), ("preprocess", prep), ("model", model)])

def metrics(y, score, threshold):
    pred = (score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(threshold=float(threshold), accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                precision=precision_score(y, pred, zero_division=0),
                recall=recall_score(y, pred, zero_division=0), f1=f1_score(y, pred, zero_division=0),
                f2=fbeta_score(y, pred, beta=2, zero_division=0),
                roc_auc=roc_auc_score(y, score), average_precision=average_precision_score(y, score),
                tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def best_threshold(y, score):
    """Maximize F2 on out-of-fold scores, favoring recall; prefer higher cutoff on ties."""
    p, r, t = precision_recall_curve(y, score)
    f2 = np.divide(5*p[:-1]*r[:-1], 4*p[:-1]+r[:-1],
                   out=np.zeros_like(t), where=(4*p[:-1]+r[:-1])>0)
    best = np.flatnonzero(np.isclose(f2, f2.max(), rtol=0, atol=1e-12))[-1]
    return float(t[best])

def chart_style():
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":10, "axes.titlesize":14,
        "axes.titleweight":"bold", "axes.spines.top":False, "axes.spines.right":False,
        "axes.labelcolor":"#24364a", "text.color":"#172c42", "figure.facecolor":"white",
        "axes.facecolor":"white", "axes.grid":True, "grid.alpha":0.17})

def save(fig, output, name):
    fig.savefig(output / name, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)

def make_plots(output, y, y_test, scores, frame, selected, default, tuned, pi):
    chart_style()
    colors = ["#6486a8", "#128b87", "#dc8b44"]
    c = y.value_counts().reindex([0,1])
    fig, ax = plt.subplots(figsize=(7,4))
    bars = ax.bar(["Normal","Failure"],c,color=[colors[0],colors[2]],width=.56)
    ax.bar_label(bars,labels=[f"{v:,} ({v/len(y):.2%})" for v in c],padding=5)
    ax.set_ylim(0,c.max()*1.16); ax.set_ylabel("Number of records"); ax.set_title("Failures are rare in the dataset")
    save(fig,output,"class_distribution.png")
    fig, (a,b) = plt.subplots(1,2,figsize=(11,4.6))
    for color,(name,score) in zip(colors,scores.items()):
        fpr,tpr,_=roc_curve(y_test,score); p,r,_=precision_recall_curve(y_test,score)
        a.plot(fpr,tpr,label=f"{name} ({roc_auc_score(y_test,score):.3f})",color=color,lw=2)
        b.plot(r,p,label=f"{name} ({average_precision_score(y_test,score):.3f})",color=color,lw=2)
    a.plot([0,1],[0,1],"--",color="#a6a6a6",lw=1); b.axhline(y_test.mean(),ls="--",color="#a6a6a6",label="Failure prevalence")
    a.set(xlabel="False positive rate",ylabel="True positive rate",title="ROC curves · test set")
    b.set(xlabel="Recall",ylabel="Precision",title="Precision–recall · test set")
    a.legend(fontsize=8,loc="lower right"); b.legend(fontsize=8,loc="lower left")
    save(fig,output,"model_curves.png")
    fig,axes=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
    for ax,m,label in zip(axes,[default,tuned],["Default cutoff","Recall-oriented cutoff"]):
        cm=np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
        # Row-normalized color keeps rare-failure cells legible.
        norm=cm/cm.sum(axis=1,keepdims=True)
        ax.imshow(norm,cmap="Blues",vmin=0,vmax=1)
        for i in range(2):
            for j in range(2):
                ax.text(j,i,f"{cm[i,j]:,}\n{norm[i,j]:.1%}",ha="center",va="center",
                        color="white" if norm[i,j]>.5 else "#172c42",fontsize=12,fontweight="bold")
        ax.set_xticks([0,1],["Normal","Failure"]); ax.set_yticks([0,1],["Normal","Failure"])
        ax.set(xlabel="Predicted class",ylabel="Actual class",title=f"{label}: {m['threshold']:.3f}")
        ax.grid(False)
    fig.suptitle(f"{selected} · held-out confusion matrices",fontweight="bold")
    save(fig,output,"confusion_matrices.png")
    fig, ax=plt.subplots(figsize=(8,4.3))
    keys=["precision","recall","f1","f2"]; loc=np.arange(len(keys))
    for j,(m,label,color) in enumerate([(default,"Default","#6486a8"),(tuned,"Tuned","#128b87")]):
        bars=ax.bar(loc+(j-.5)*.34,[m[k] for k in keys],width=.34,label=label,color=color)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
    ax.set_xticks(loc,["Precision","Recall","F1","F2"]); ax.set_ylim(0,1.12)
    ax.set_ylabel("Score"); ax.set_title("Failure detection trade-off"); ax.legend(loc="upper right")
    save(fig,output,"threshold_tradeoff.png")
    fig,ax=plt.subplots(figsize=(8,4.4)); x=np.arange(len(frame))
    for j,(col,label,color) in enumerate([("train_ap","Train AP","#6486a8"),("cv_ap","CV AP","#128b87"),("test_ap","Test AP","#dc8b44")]):
        bars=ax.bar(x+(j-1)*.25,frame[col],width=.25,label=label,color=color)
        ax.bar_label(bars,fmt="%.2f",padding=3,fontsize=9)
    ax.set_xticks(x,frame["model"]); ax.set_ylim(0,1.16); ax.set_ylabel("Average precision")
    ax.set_title("Generalization check · rare-event ranking"); ax.legend(loc="upper left",ncol=3,fontsize=9)
    save(fig,output,"model_comparison.png")
    fig,ax=plt.subplots(figsize=(8,4.5))
    pi=pi.sort_values("mean_ap_decrease")
    ax.barh(pi["feature"],pi["mean_ap_decrease"],xerr=pi["std"],color="#128b87",alpha=.86,capsize=3)
    ax.axvline(0,color="#6b7280",lw=.8); ax.set_xlabel("Decrease in test average precision after shuffling")
    ax.set_title("Sensor importance · permutation analysis")
    save(fig,output,"feature_importance.png")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=ROOT/"data"/"predictive_maintenance.csv")
    parser.add_argument("--output",type=Path,default=ROOT/"results")
    parser.add_argument("--model-dir",type=Path,default=ROOT/"models")
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True); args.model_dir.mkdir(parents=True,exist_ok=True)
    if not args.data.is_file():
        parser.error(f"Dataset not found: {args.data}. Place your CSV in data/ or use --data.")
    d=pd.read_csv(args.data)
    X=validate_features(d)
    y=pd.to_numeric(d["Target"],errors="raise")
    if y.isna().any() or not y.isin([0,1]).all() or y.nunique()!=2:
        raise ValueError("Target must contain both binary classes (0 and 1).")
    y=y.astype(int)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.3,random_state=SEED,stratify=y)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    candidates={
      "Logistic Regression":LogisticRegression(max_iter=2000,class_weight="balanced",random_state=SEED),
      "Random Forest":RandomForestClassifier(n_estimators=200,min_samples_leaf=2,class_weight="balanced_subsample",random_state=SEED,n_jobs=1),
      "Gradient Boosting":GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=.07,random_state=SEED),
    }
    fitted={}; scores={}; oof={}; validation=[]
    for name,model in candidates.items():
        pipe=build_pipeline(model)
        prob=cross_val_predict(pipe,Xtr,ytr,cv=cv,method="predict_proba",n_jobs=1)[:,1]
        oof[name]=prob
        threshold=best_threshold(ytr,prob)
        val=metrics(ytr,prob,threshold)
        validation.append({"model":name,**val})
        print(f"{name}: training CV AP={val['average_precision']:.4f}; tuned cutoff={threshold:.4f}",flush=True)
        pipe.fit(Xtr,ytr); fitted[name]=pipe
    # Select using only out-of-fold TRAINING data, not the test scores.
    best=max(validation,key=lambda m:m["average_precision"])
    selected=best["model"]; threshold=best["threshold"]; final=fitted[selected]
    print(f"Selected on CV AP: {selected}. Evaluating held-out test now.",flush=True)
    rows=[]; testrows=[]
    for val in validation:
        name=val["model"]; pipe=fitted[name]
        score=pipe.predict_proba(Xte)[:,1]; scores[name]=score
        train_score=pipe.predict_proba(Xtr)[:,1]
        default=metrics(yte,score,.5); tune=metrics(yte,score,val["threshold"])
        rows.append({"model":name,"train_ap":average_precision_score(ytr,train_score),
                    "cv_ap":val["average_precision"],"test_ap":default["average_precision"],
                    "test_roc_auc":default["roc_auc"],"test_accuracy_default":default["accuracy"],
                    "test_recall_default":default["recall"],"test_precision_default":default["precision"],
                    "test_recall_tuned":tune["recall"],"test_precision_tuned":tune["precision"],"test_f2_tuned":tune["f2"]})
        testrows.extend([{"model":name,"cutoff_policy":"default",**default},{"model":name,"cutoff_policy":"tuned_on_cv",**tune}])
    frame=pd.DataFrame(rows)
    frame.to_csv(args.output/"model_comparison.csv",index=False,float_format="%.8f")
    pd.DataFrame(validation).to_csv(args.output/"training_cv_metrics.csv",index=False,float_format="%.8f")
    pd.DataFrame(testrows).to_csv(args.output/"test_metrics.csv",index=False,float_format="%.8f")
    default=metrics(yte,scores[selected],.5); tuned=metrics(yte,scores[selected],threshold)
    permutation=permutation_importance(final,Xte,yte,scoring="average_precision",n_repeats=8,random_state=SEED,n_jobs=1)
    pi=pd.DataFrame({"feature":RAW_FEATURES,"mean_ap_decrease":permutation.importances_mean,"std":permutation.importances_std})
    pi.to_csv(args.output/"feature_importance.csv",index=False,float_format="%.8f")
    info={"dataset":{"rows":len(d),"columns":len(d.columns),"failures":int(y.sum()),"normal":int((y==0).sum()),
            "missing_cells":int(d.isna().sum().sum()),"duplicate_sensor_rows":int(X.duplicated().sum()),
            "target_failure_type_disagreements":int(((d["Failure Type"]!="No Failure")!=y.astype(bool)).sum()) if "Failure Type" in d else None,
            "sha256":hashlib.sha256(args.data.read_bytes()).hexdigest()},
          "split":{"seed":SEED,"train_rows":len(ytr),"train_failures":int(ytr.sum()),
                   "test_rows":len(yte),"test_failures":int(yte.sum()),"cv_folds":5},
          "selection":"Highest training out-of-fold average precision; cutoff maximizes training out-of-fold F2.",
          "selected_model":selected,"validation":best,"test_default":default,"test_tuned":tuned,
          "sklearn_version":sklearn.__version__}
    (args.output/"summary.json").write_text(json.dumps(info,indent=2)+"\n",encoding="utf-8")
    joblib.dump({"pipeline":final,"threshold":threshold,"model_name":selected,
                 "raw_features":RAW_FEATURES,"sklearn_version":sklearn.__version__},args.model_dir/"predictive_maintenance.joblib",compress=3)
    make_plots(args.output,y,yte,scores,frame,selected,default,tuned,pi)
    print(frame.to_string(index=False,float_format=lambda v:f"{v:.4f}"))
    print(json.dumps({"selected_model":selected,"default":default,"tuned":tuned},indent=2))
if __name__=="__main__":
    main()
