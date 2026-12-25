"""Train one candidate model and save it with its preprocessing.

Reused from: Individual Project notebook 4 (Model Training Supervised), using the
tuned LightGBM parameters found there. Blocks marked CHANGED or NEW differ from
the notebook.

Laptop:     python src/ml/train.py --train-dir data/processed/train --model-dir models --model-type lightgbm
SageMaker:  the training image's entry point. SageMaker starts it as "train.py train"; the
            Dockerfile sets SM_CHANNEL_TRAIN and SM_MODEL_DIR to the standard /opt/ml paths.
"""
import argparse
import json
import os
import tarfile
from datetime import datetime, timezone

import joblib
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from prepare import CATEGORICAL, LABEL, NUMERIC, SENSITIVE

SEED = 42

# CHANGED (14): notebook 4's best Optuna parameters are fixed here; no tuning runs in the pipeline.
# CHANGED (15): subsample_freq=1 added, because LightGBM ignores subsample when it is 0.
# CHANGED (16): class_weight="balanced" replaces SMOTE.
LGBM_PARAMS = dict(
    n_estimators=297, max_depth=8, learning_rate=0.04152511932669979,
    subsample=0.6430885881537841, subsample_freq=1, colsample_bytree=0.6132847917612475,
    reg_alpha=1.213819566426846e-05, reg_lambda=3.130373095414198e-06,
    num_leaves=57, min_child_samples=21, class_weight="balanced",
    random_state=SEED, verbose=-1,
)


def parse_args():
    # NEW (17): SageMaker passes hyperparameters as arguments and data paths as SM_* variables.
    # CHANGED (22): settings can also come from environment variables, because the custom training
    # image gets them from the pipeline (MODEL_TYPE is a pipeline parameter, MODEL_VERSION the release label).
    p = argparse.ArgumentParser()
    p.add_argument("--model-type", default=os.environ.get("MODEL_TYPE", "lightgbm"),
                   choices=["lightgbm", "logreg", "dummy"])
    p.add_argument("--train-dir", default=os.environ.get("SM_CHANNEL_TRAIN", "data/processed/train"))
    p.add_argument("--model-dir", default=os.environ.get("SM_MODEL_DIR", "models"))
    p.add_argument("--git-commit", default=os.environ.get("GIT_COMMIT", "unknown"))
    # NEW (21): decision threshold is a setting. 0.40 was chosen on a validation split of the TRAINING data
    # (test set untouched): recall rose from about 0.70 to 0.77 for a 0.016 drop in macro-F1, because
    # missing an at-risk student costs more than one extra tutor check-in.
    p.add_argument("--threshold", type=float, default=float(os.environ.get("DECISION_THRESHOLD", "0.40")))
    p.add_argument("--model-version", default=os.environ.get("MODEL_VERSION", "local"))
    # NEW (26): when training runs as a Processing job (accounts with no training-job quota),
    # nothing packs the model for us, so train.py writes model.tar.gz itself.
    p.add_argument("--archive", default=os.environ.get("MODEL_ARCHIVE"),
                   help="Also write model.tar.gz to this path (same layout as a SageMaker Training job).")
    # CHANGED (22): SageMaker adds the word "train" when it starts a custom container; ignore it.
    args, _ = p.parse_known_args()
    return args


def feature_columns(df):
    cats = [c for c in CATEGORICAL + SENSITIVE if c in df.columns]
    nums = [c for c in NUMERIC if c in df.columns]
    return cats, nums


def build_model(model_type, cats, nums):
    # NEW (18): encoders live inside the saved pipeline and are fitted on training data only,
    # so the endpoint accepts readable values such as "BBB" and "2014J".
    if model_type == "lightgbm":
        pre = ColumnTransformer([
            ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats),
            ("num", "passthrough", nums),
        ], verbose_feature_names_out=False).set_output(transform="pandas")
        clf = LGBMClassifier(**LGBM_PARAMS)
    elif model_type == "logreg":
        # Weaker candidate kept from notebook 4 for comparison and the gate demo.
        pre = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore"), cats),
            ("num", StandardScaler(), nums),
        ], verbose_feature_names_out=False)
        clf = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)
    else:
        # NEW (19): a model that guesses; it must always fail the release gate.
        pre = ColumnTransformer([("num", "passthrough", nums)], verbose_feature_names_out=False)
        clf = DummyClassifier(strategy="stratified", random_state=SEED)
    return Pipeline([("pre", pre), ("clf", clf)])


def main():
    args = parse_args()
    train_path = os.path.join(args.train_dir, "train.csv")
    df = pd.read_csv(train_path)
    cats, nums = feature_columns(df)
    for c in cats:
        df[c] = df[c].astype(str)

    model = build_model(args.model_type, cats, nums)
    model.fit(df[cats + nums], df[LABEL])

    # NEW (20): one file holds preprocessing + model, plus metadata so every prediction can be
    # traced to the training run that produced it.
    os.makedirs(args.model_dir, exist_ok=True)
    joblib.dump(model, os.path.join(args.model_dir, "model.joblib"))
    metadata = {
        "model_type": args.model_type,
        "categorical": cats,
        "numeric": nums,
        "training_job": os.environ.get("TRAINING_JOB_NAME", "local"),
        "git_commit": args.git_commit,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "train_rows": int(len(df)),
        "threshold": args.threshold,
        "model_version": args.model_version,
    }
    with open(os.path.join(args.model_dir, "model_metadata.json"), "w") as fh:
        json.dump(metadata, fh, indent=2)
    # NEW (23): the release label travels inside model.tar.gz, so the endpoint can report which
    # release answered (the workshop's modelVersion check after deployment and rollback).
    with open(os.path.join(args.model_dir, "model-version.txt"), "w") as fh:
        fh.write(args.model_version + "\n")
    if args.archive:
        os.makedirs(os.path.dirname(os.path.abspath(args.archive)), exist_ok=True)
        with tarfile.open(args.archive, "w:gz") as tar:
            for name in ("model.joblib", "model_metadata.json", "model-version.txt"):
                tar.add(os.path.join(args.model_dir, name), arcname=name)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
