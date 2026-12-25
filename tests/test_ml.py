"""Tests for the ML code: data fixes, release gate, failure test, serving code and pipeline definition.

NEW file. Runs on fabricated data only, so it works in GitHub Actions without AWS or OULAD.
    pytest -v tests/test_ml.py
"""
import importlib.util
import json
import os
import subprocess
import sys
import tarfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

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
import serve  # noqa: E402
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
    assert out["model_type"] == "lightgbm" and out["modelVersion"]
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


# ---------- container entry points and HTTP server ----------

def test_train_cli_accepts_sagemaker_train_argument(splits, tmp_path):
    """SageMaker starts the training image as "train.py train"; the release label must be saved."""
    tr, _ = splits
    data, model = tmp_path / "train", tmp_path / "model"
    data.mkdir()
    tr.to_csv(data / "train.csv", index=False)
    env = {**os.environ, "SM_CHANNEL_TRAIN": str(data), "SM_MODEL_DIR": str(model),
           "MODEL_VERSION": "v-test", "MODEL_TYPE": "dummy"}
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "ml", "train.py"), "train"],
                   check=True, env=env, capture_output=True)
    assert (model / "model-version.txt").read_text().strip() == "v-test"
    assert json.loads((model / "model_metadata.json").read_text())["model_type"] == "dummy"


def test_train_cli_writes_model_archive(splits, tmp_path):
    """Processing-job training: train.py packs model.tar.gz itself, in the layout evaluate.py reads."""
    tr, te = splits
    data = tmp_path / "train"
    data.mkdir()
    tr.to_csv(data / "train.csv", index=False)
    archive = tmp_path / "out" / "model.tar.gz"
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "ml", "train.py"),
                    "--train-dir", str(data), "--model-dir", str(tmp_path / "work"),
                    "--archive", str(archive), "--model-type", "dummy", "--model-version", "v-proc"],
                   check=True, capture_output=True)
    with tarfile.open(archive) as tar:
        assert sorted(tar.getnames()) == ["model-version.txt", "model.joblib", "model_metadata.json"]
    model, meta = evaluate.load_model(str(archive.parent))
    assert evaluate.evaluate(model, meta, te.copy())["modelVersion"] == "v-proc"


def test_evaluate_reads_model_archive_from_read_only_folder(splits, tmp_path):
    tr, te = splits
    model, meta, _ = fit_and_score("dummy", tr, te)
    meta["model_version"] = "v-archive"
    work, archive = tmp_path / "work", tmp_path / "archive"
    work.mkdir(); archive.mkdir()
    joblib.dump(model, work / "model.joblib")
    (work / "model_metadata.json").write_text(json.dumps(meta))
    with tarfile.open(archive / "model.tar.gz", "w:gz") as tar:
        for name in ("model.joblib", "model_metadata.json"):
            tar.add(work / name, arcname=name)
    archive.chmod(0o555)
    try:
        loaded, loaded_meta = evaluate.load_model(str(archive))
    finally:
        archive.chmod(0o755)
    report = evaluate.evaluate(loaded, loaded_meta, te.copy())
    assert report["modelVersion"] == "v-archive"
    assert report["binary_classification_metrics"]["recall"]["value"] == report["metrics"]["at_risk_recall"]["value"]


@pytest.fixture(scope="module")
def http_server(served):
    bundle, sample = served
    os.environ["MODEL_VERSION"] = "v-http"
    server = ThreadingHTTPServer(("127.0.0.1", 0), serve.InferenceHandler)
    server.bundle = bundle
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", sample
    server.shutdown()
    os.environ.pop("MODEL_VERSION", None)


def call(url, body=None, content_type="application/json"):
    data = None if body is None else (body if isinstance(body, bytes) else json.dumps(body).encode())
    req = urllib.request.Request(url, data=data, headers={"Content-Type": content_type})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_http_ping_and_prediction(http_server):
    url, sample = http_server
    assert call(f"{url}/ping") == (200, {"status": "ok"})
    status, body = call(f"{url}/invocations", {"instances": [sample]})
    assert status == 200 and body["modelVersion"] == "v-http"
    assert 0 <= body["predictions"][0]["risk_probability"] <= 1


@pytest.mark.parametrize("body, content_type, expected", [
    ({"instances": [{"early_avg_score": 150}]}, "application/json", 400),
    (b"{not json", "application/json", 400),
    (b"hello", "text/plain", 415),
])
def test_http_rejects_bad_requests(http_server, body, content_type, expected):
    url, _ = http_server
    status, reply = call(f"{url}/invocations", body, content_type)
    assert status == expected and reply["error"]


def test_startup_probe_is_valid(served):
    bundle, _ = served
    out = serve.predict(bundle, json.dumps(serve.startup_probe(bundle["meta"])))
    assert len(out["predictions"]) == 1


# ---------- pipeline definition ----------

@pytest.mark.parametrize("mode, train_type", [("processing", "Processing"), ("training", "Training")])
def test_pipeline_definition_has_gate_from_release_criteria(mode, train_type):
    spec = importlib.util.spec_from_file_location(
        "pipeline_definition", os.path.join(ROOT, "scripts", "pipeline-definition.py"))
    pd_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pd_mod)
    minimums = pd_mod.load_minimums(os.path.join(ROOT, "config", "release_criteria.yaml"))
    definition = pd_mod.build("bucket", "s3://bucket/raw-data/x/", "train@sha256:a", "serve@sha256:b",
                              "arn:aws:iam::123456789012:role/r", "student-risk-registry", "v1",
                              "ml.t3.large", "ml.t3.medium", "ml.t2.medium", minimums, training_mode=mode)
    text = json.dumps(definition)                            # must be plain JSON
    steps = {s["Name"]: s for s in definition["Steps"]}
    assert list(steps) == ["PrepareData", "TrainModel", "EvaluateModel", "CheckReleaseCriteria"]
    assert steps["TrainModel"]["Type"] == train_type
    assert "Steps.TrainModel." in json.dumps(steps["EvaluateModel"])   # evaluation waits for training
    assert "Steps.TrainModel." in text.split('"RegisterCandidate"')[1]  # registry gets the trained model
    params = {p["Name"]: p["DefaultValue"] for p in definition["Parameters"]}
    for metric, name in pd_mod.GATE.items():
        assert params[name] == CRITERIA[metric]["min"]
    gate_step = steps["CheckReleaseCriteria"]["Arguments"]
    assert len(gate_step["Conditions"]) == 3
    assert gate_step["IfSteps"][0]["Arguments"]["ModelApprovalStatus"] == "PendingManualApproval"
    assert gate_step["ElseSteps"][0]["Type"] == "Fail"
