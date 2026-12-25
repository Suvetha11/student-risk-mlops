"""Tests for the ML code: data fixes, release gate, failure test and serving code.

NEW file. Runs on fabricated data only, so it works in GitHub Actions without AWS or OULAD.
    pytest -v tests/test_ml.py
"""
import json
import os
import sys

import joblib
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src", "ml"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

import evaluate  # noqa: E402
import gate  # noqa: E402
import inference  # noqa: E402
import prepare  # noqa: E402
import train  # noqa: E402
from synthetic_oulad import make_raw  # noqa: E402

CRITERIA = gate.load_criteria(os.path.join(ROOT, "config", "release_criteria.yaml"))


@pytest.fixture(scope="module")
def raw():
    t = make_raw(n_students=1500, seed=7)
    return (t["studentInfo.csv"], t["studentRegistration.csv"], t["studentVle.csv"],
            t["studentAssessment.csv"], t["assessments.csv"])


@pytest.fixture(scope="module")
def splits(raw):
    df, _ = prepare.build_dataset(*raw)
    tr, te = prepare.split(df)
    return tr.drop(columns="id_student"), te.drop(columns="id_student")


def fit_and_score(model_type, tr, te):
    cats, nums = train.feature_columns(tr)
    model = train.build_model(model_type, cats, nums)
    model.fit(tr[cats + nums], tr[prepare.LABEL])
    meta = {"model_type": model_type, "training_job": "test", "categorical": cats,
            "numeric": nums, "threshold": 0.5}
    return model, meta, evaluate.evaluate(model, meta, te.copy())


# ---------- data preparation fixes ----------

def test_one_row_per_enrolment_not_per_student(raw):
    info, reg, vle, sa, ad = raw
    df, _ = prepare.build_dataset(*raw)
    gone = reg[reg.date_unregistration <= prepare.CUTOFF_DAY]
    assert len(df) == len(info) - len(gone)
    assert df.groupby("id_student").size().max() == 2      # some students take two modules


def test_students_who_left_before_day_70_are_excluded(raw):
    info, reg, *_ = raw
    df, _ = prepare.build_dataset(*raw)
    left = set(reg[reg.date_unregistration <= 70].id_student) - set(
        reg[reg.date_unregistration.isna() | (reg.date_unregistration > 70)].id_student)
    assert not (set(df.id_student) & left)


def test_no_submission_means_zero_and_flag(raw):
    df, _ = prepare.build_dataset(*raw)
    none = df[df.early_submission_count == 0]
    assert len(none) > 0
    assert (none.has_early_submission == 0).all()
    assert (none.early_avg_score == 0).all()


def test_late_submissions_come_from_dates():
    sa = pd.DataFrame({"id_assessment": [1, 2], "id_student": [9, 9],
                       "date_submitted": [25, 18], "is_banked": [0, 0], "score": [60, 70]})
    ad = pd.DataFrame({"code_module": ["AAA"] * 2, "code_presentation": ["2014J"] * 2,
                       "id_assessment": [1, 2], "assessment_type": ["TMA"] * 2,
                       "date": [20, 50], "weight": [50.0, 50.0]})
    f, due = prepare.assessment_features(sa, ad)
    assert f.early_late_submissions.iloc[0] == 1             # submitted day 25, due day 20
    assert due.early_assessments_due.iloc[0] == 2


def test_train_and_test_share_no_students(raw):
    df, _ = prepare.build_dataset(*raw)
    tr, te = prepare.split(df)
    assert not set(tr.id_student) & set(te.id_student)


def test_sensitive_columns_excluded_by_default(raw):
    _, features = prepare.build_dataset(*raw)
    assert not set(prepare.SENSITIVE) & set(features)


# ---------- release gate ----------

def test_gate_logic():
    ok, reasons = gate.passes({"at_risk_recall": 0.9, "macro_f1": 0.9, "roc_auc": 0.95}, CRITERIA)
    assert ok and not reasons
    ok, reasons = gate.passes({"at_risk_recall": 0.5, "macro_f1": 0.9, "roc_auc": 0.95}, CRITERIA)
    assert not ok and "at_risk_recall" in reasons[0]
    ok, reasons = gate.passes({"macro_f1": 0.9}, CRITERIA)
    assert not ok and any("missing" in r for r in reasons)


def test_failing_model_is_rejected(splits):
    """The local failure test: a model that guesses must never be registered."""
    tr, te = splits
    _, _, report = fit_and_score("dummy", tr, te)
    ok, reasons = gate.passes(report["metrics"], CRITERIA)
    print("\nDummy model metrics:", json.dumps(report["metrics"]))
    print("Gate decision: REJECTED" if not ok else "Gate decision: PASS", reasons)
    assert not ok and reasons


def test_good_model_passes(splits):
    tr, te = splits
    _, _, report = fit_and_score("lightgbm", tr, te)
    ok, reasons = gate.passes(report["metrics"], CRITERIA)
    print("\nLightGBM metrics:", json.dumps(report["metrics"]))
    assert ok, reasons


# ---------- serving code ----------

@pytest.fixture(scope="module")
def served(splits, tmp_path_factory):
    tr, te = splits
    model, meta, _ = fit_and_score("lightgbm", tr, te)
    d = tmp_path_factory.mktemp("model")
    joblib.dump(model, d / "model.joblib")
    (d / "model_metadata.json").write_text(json.dumps(meta))
    bundle = inference.model_fn(str(d))
    sample = te.drop(columns=prepare.LABEL).iloc[0].to_dict()
    sample = {k: (v if isinstance(v, str) else float(v)) for k, v in sample.items()}
    return bundle, sample


def test_inference_round_trip(served):
    bundle, sample = served
    X = inference.input_fn(json.dumps({"instances": [sample]}), "application/json")
    body, ctype = inference.output_fn(inference.predict_fn(X, bundle), "application/json")
    out = json.loads(body)
    assert ctype == "application/json"
    assert out["model_type"] == "lightgbm" and out["model_version"]
    p = out["predictions"][0]
    assert 0 <= p["risk_probability"] <= 1 and isinstance(p["at_risk"], bool)
    assert len(p["top_factors"]) <= 3


@pytest.mark.parametrize("change, message", [
    ({"early_avg_score": 140}, "between 0 and 100"),
    ({"early_active_days": -3}, "negative"),
    ({"code_module": ""}, "non-empty"),
    ({"early_total_clicks": "lots"}, "number"),
])
def test_inference_rejects_bad_input(served, change, message):
    _, sample = served
    with pytest.raises(ValueError, match=message):
        inference.input_fn(json.dumps({**sample, **change}), "application/json")


def test_inference_rejects_missing_fields(served):
    _, sample = served
    sample = {k: v for k, v in sample.items() if k != "studied_credits"}
    with pytest.raises(ValueError, match="missing fields"):
        inference.input_fn(json.dumps(sample), "application/json")
