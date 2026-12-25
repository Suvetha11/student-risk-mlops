"""Score a trained model on the held-out test set and write evaluation.json.

NEW file. The metrics come from notebook 4, but this script, its output format and
the at-risk-first reporting are new for the deployment pipeline.

Laptop:     python src/ml/evaluate.py --model-dir models --test-dir data/processed/test --out-dir reports
SageMaker:  runs in a Processing job; the pipeline's ConditionStep reads evaluation.json.
"""
import argparse
import json
import os
import tarfile
import tempfile

import joblib
import pandas as pd
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)

LABEL = "at_risk"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model-dir", default="/opt/ml/processing/model")
    p.add_argument("--test-dir", default="/opt/ml/processing/test")
    p.add_argument("--out-dir", default="/opt/ml/processing/evaluation")
    return p.parse_args()


def load_model(model_dir):
    # SageMaker hands the processing job model.tar.gz; unpack it if it is there.
    # CHANGED (24): unpacked into a temporary folder, because the input folder may be read-only.
    tar_path = os.path.join(model_dir, "model.tar.gz")
    if os.path.exists(tar_path):
        model_dir = tempfile.mkdtemp(prefix="model-")
        with tarfile.open(tar_path) as tar:
            if hasattr(tarfile, "data_filter"):      # safe extraction where Python supports it
                tar.extractall(model_dir, filter="data")
            else:
                tar.extractall(model_dir)
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    with open(os.path.join(model_dir, "model_metadata.json")) as fh:
        meta = json.load(fh)
    return model, meta


def evaluate(model, meta, test):
    cols = meta["categorical"] + meta["numeric"]
    for c in meta["categorical"]:
        test[c] = test[c].astype(str)
    y = test[LABEL]
    prob = model.predict_proba(test[cols])[:, 1]
    pred = (prob >= meta["threshold"]).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    metrics = {
        "at_risk_recall": recall_score(y, pred, pos_label=1, zero_division=0),
        "at_risk_precision": precision_score(y, pred, pos_label=1, zero_division=0),
        "macro_f1": f1_score(y, pred, average="macro", zero_division=0),
        "roc_auc": roc_auc_score(y, prob),
        "accuracy": accuracy_score(y, pred),
    }
    return {
        # NEW (25): the release label, so the evaluation report in the registry names its release.
        "modelVersion": meta.get("model_version", "local"),
        "model_type": meta["model_type"],
        "training_job": meta["training_job"],
        "test_rows": int(len(test)),
        # Shape read by the pipeline: metrics.<name>.value
        "metrics": {k: {"value": round(float(v), 4)} for k, v in metrics.items()},
        # NEW (25): the same numbers under SageMaker's standard names, so Studio shows them on the
        # model version's page in the registry.
        "binary_classification_metrics": {
            "recall": {"value": round(float(metrics["at_risk_recall"]), 4)},
            "precision": {"value": round(float(metrics["at_risk_precision"]), 4)},
            "auc": {"value": round(float(metrics["roc_auc"]), 4)},
            "accuracy": {"value": round(float(metrics["accuracy"]), 4)},
        },
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
    }


def main():
    args = parse_args()
    model, meta = load_model(args.model_dir)
    test = pd.read_csv(os.path.join(args.test_dir, "test.csv"))
    report = evaluate(model, meta, test)
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "evaluation.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
