"""Prediction logic for the serving container: load, check input, predict, format.

NEW file. serve.py (the HTTP server) calls model_fn once at start-up, then input_fn,
predict_fn and output_fn for every request.

Request body (application/json), one student or several:
    {"instances": [{"code_module": "BBB", "code_presentation": "2014J", ..., "early_avg_score": 41.5}]}
Response:
    {"modelVersion": "v1-lightgbm", "model_type": "lightgbm",
     "predictions": [{"risk_probability": 0.81, "at_risk": true,
                      "top_factors": [{"feature": "early_missed_submissions", "label": "...", "value": 2}]}]}
"""
import json
import os

import joblib
import numpy as np
import pandas as pd

# Plain-English names, so the foundation model and tutors never see raw column names.
FACTOR_LABELS = {
    "early_total_clicks": "total learning-platform clicks in the first 10 weeks",
    "early_active_days": "days active on the learning platform",
    "early_clicks_per_active_day": "clicks per active day",
    "early_max_clicks_day": "most clicks in a single day",
    "early_engagement_span": "days between first and last platform activity",
    "early_unique_resources": "different learning resources used",
    "early_assessments_due": "assessments due so far",
    "early_submission_count": "assessments submitted",
    "early_missed_submissions": "assessments due but not submitted",
    "early_late_submissions": "late submissions",
    "early_avg_score": "average assessment score",
    "early_min_score": "lowest assessment score",
    "early_weighted_avg": "weighted average assessment score",
    "has_early_submission": "has submitted any assessment",
    "num_of_prev_attempts": "previous attempts at this module",
    "studied_credits": "credits being studied",
    "code_module": "module",
    "code_presentation": "module presentation",
    "region": "region",
    "highest_education": "highest previous education",
    "imd_band": "deprivation band of home area",
}
SCORE_FIELDS = {"early_avg_score", "early_min_score", "early_weighted_avg"}
MAX_INSTANCES = 100

# The container passes the loaded model to predict_fn only, so input_fn and output_fn
# read the feature list and version from this copy.
_CACHE = {}


def model_fn(model_dir):
    model = joblib.load(os.path.join(model_dir, "model.joblib"))
    with open(os.path.join(model_dir, "model_metadata.json")) as fh:
        meta = json.load(fh)
    _CACHE.update({"model": model, "meta": meta})
    return _CACHE


def _validate(record, meta):
    if not isinstance(record, dict):
        raise ValueError("each instance must be a JSON object")
    missing = [c for c in meta["categorical"] + meta["numeric"] if c not in record]
    if missing:
        raise ValueError(f"missing fields: {', '.join(missing)}")
    clean = {}
    for c in meta["categorical"]:
        if not isinstance(record[c], str) or not record[c].strip() or len(record[c]) > 64:
            raise ValueError(f"{c} must be a non-empty text value")
        clean[c] = record[c].strip()
    for c in meta["numeric"]:
        v = record[c]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not np.isfinite(v):
            raise ValueError(f"{c} must be a number")
        if v < 0:
            raise ValueError(f"{c} cannot be negative")
        if c in SCORE_FIELDS and v > 100:
            raise ValueError(f"{c} must be between 0 and 100")
        if c == "has_early_submission" and v not in (0, 1):
            raise ValueError("has_early_submission must be 0 or 1")
        clean[c] = float(v)
    return clean


def input_fn(request_body, content_type):
    if content_type != "application/json":
        raise ValueError(f"unsupported content type {content_type}; send application/json")
    body = json.loads(request_body)
    records = body.get("instances", [body]) if isinstance(body, dict) else body
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_INSTANCES:
        raise ValueError(f"send between 1 and {MAX_INSTANCES} instances")
    meta = _CACHE["meta"]
    return pd.DataFrame([_validate(r, meta) for r in records])


def _top_factors(model, X, n=3):
    """Per-student features pushing most towards 'at risk' (LightGBM's own contributions)."""
    clf = model.named_steps["clf"]
    if not hasattr(clf, "booster_"):
        return [[] for _ in range(len(X))]
    pre = model.named_steps["pre"]
    Xt = pre.transform(X)
    names = list(pre.get_feature_names_out())
    contrib = clf.booster_.predict(Xt, pred_contrib=True)[:, :-1]   # last column is the bias
    out = []
    for i in range(len(X)):
        order = np.argsort(-contrib[i])
        rows = []
        for j in order[:n]:
            if contrib[i][j] <= 0:
                break
            f = names[j]
            v = X.iloc[i][f]
            rows.append({"feature": f, "label": FACTOR_LABELS.get(f, f),
                         "value": v if isinstance(v, str) else round(float(v), 2)})
        out.append(rows)
    return out


def predict_fn(X, model_bundle):
    model, meta = model_bundle["model"], model_bundle["meta"]
    cols = meta["categorical"] + meta["numeric"]
    prob = model.predict_proba(X[cols])[:, 1]
    factors = _top_factors(model, X[cols])
    return [{"risk_probability": round(float(p), 4),
             "at_risk": bool(p >= meta["threshold"]),
             "top_factors": f} for p, f in zip(prob, factors)]


def output_fn(predictions, accept="application/json"):
    meta = _CACHE["meta"] if _CACHE else {}
    body = {
        # The release label written by train.py (model-version.txt); scripts/deploy-approved.sh
        # checks it after every deployment and rollback.
        "modelVersion": os.environ.get("MODEL_VERSION", meta.get("model_version", "unknown")),
        "model_type": meta.get("model_type", "unknown"),
        "predictions": predictions,
    }
    return json.dumps(body), "application/json"

