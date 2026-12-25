"""Build the early-prediction dataset (first 70 days) from the raw OULAD files.

Reused from: Individual Project notebook 2 (Data Preparation Early) and
notebook 5 (late-submission logic). Blocks marked CHANGED or NEW differ from
the notebooks; unmarked blocks are reused as they were.

Runs the same way on a laptop and inside a SageMaker Processing job:
    python src/ml/prepare.py --raw-dir data/raw --out-dir data/processed
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

CUTOFF_DAY = 70
SEED = 42
KEY = ["id_student", "code_module", "code_presentation"]

# NEW (1): column groups are defined once and shared with train.py and inference.py.
CATEGORICAL = ["code_module", "code_presentation", "region", "highest_education", "imd_band"]
SENSITIVE = ["gender", "age_band", "disability"]
NUMERIC = [
    "num_of_prev_attempts", "studied_credits",
    "early_total_clicks", "early_active_days", "early_clicks_per_active_day",
    "early_max_clicks_day", "early_engagement_span", "early_unique_resources",
    "early_assessments_due", "early_submission_count", "early_missed_submissions",
    "early_late_submissions", "early_avg_score", "early_min_score",
    "early_weighted_avg", "has_early_submission",
]
LABEL = "at_risk"


def parse_args():
    # NEW (2): paths come from arguments, with SageMaker Processing defaults instead of Google Drive.
    p = argparse.ArgumentParser()
    p.add_argument("--raw-dir", default=os.environ.get("RAW_DIR", "/opt/ml/processing/input"))
    p.add_argument("--out-dir", default=os.environ.get("OUT_DIR", "/opt/ml/processing/output"))
    p.add_argument("--include-sensitive", action="store_true",
                   help="Keep gender, age_band and disability as features (off by default).")
    p.add_argument("--test-size", type=float, default=0.2)
    return p.parse_args()


def load_raw(raw_dir):
    info = pd.read_csv(os.path.join(raw_dir, "studentInfo.csv"))
    reg = pd.read_csv(os.path.join(raw_dir, "studentRegistration.csv"))
    vle = pd.read_csv(os.path.join(raw_dir, "studentVle.csv"))
    sa = pd.read_csv(os.path.join(raw_dir, "studentAssessment.csv"))
    ad = pd.read_csv(os.path.join(raw_dir, "assessments.csv"))
    for df, cols in [(sa, ["date_submitted", "score"]), (ad, ["date", "weight"]),
                     (reg, ["date_registration", "date_unregistration"])]:
        for c in cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return info, reg, vle, sa, ad


def vle_features(vle):
    early = vle[vle["date"] <= CUTOFF_DAY]
    # CHANGED (3): grouped by student + module + presentation, not id_student alone.
    # CHANGED (4): clicks are summed per day first, so "max clicks in a day" is really per day.
    daily = early.groupby(KEY + ["date"], as_index=False)["sum_click"].sum()
    f = daily.groupby(KEY).agg(
        early_total_clicks=("sum_click", "sum"),
        early_active_days=("date", "nunique"),
        early_max_clicks_day=("sum_click", "max"),
        first_day=("date", "min"),
        last_day=("date", "max"),
    ).reset_index()
    f["early_clicks_per_active_day"] = f["early_total_clicks"] / f["early_active_days"]
    f["early_engagement_span"] = f["last_day"] - f["first_day"]
    res = early.groupby(KEY)["id_site"].nunique().rename("early_unique_resources").reset_index()
    return f.drop(columns=["first_day", "last_day"]).merge(res, on=KEY, how="left")


def assessment_features(sa, ad):
    ad = ad.rename(columns={"date": "deadline"})
    # NEW (5): how many assessments were due by day 70 in each module presentation.
    due = (ad[ad["deadline"] <= CUTOFF_DAY]
           .groupby(["code_module", "code_presentation"]).size()
           .rename("early_assessments_due").reset_index())

    m = sa.merge(ad[["id_assessment", "code_module", "code_presentation", "deadline", "weight"]],
                 on="id_assessment", how="inner")
    # CHANGED (6): count only work that was due AND actually submitted by day 70.
    m = m[(m["deadline"] <= CUTOFF_DAY) & (m["date_submitted"] <= CUTOFF_DAY)].copy()
    # CHANGED (7): late = submitted after the deadline (notebook 2 summed is_banked instead).
    m["is_late"] = (m["date_submitted"] > m["deadline"]).astype(int)
    m["w"] = m["weight"].fillna(0)
    m["ws"] = m["score"] * m["w"]

    f = m.groupby(KEY).agg(
        early_submission_count=("id_assessment", "count"),
        early_late_submissions=("is_late", "sum"),
        early_avg_score=("score", "mean"),
        early_min_score=("score", "min"),
        w_sum=("w", "sum"),
        ws_sum=("ws", "sum"),
    ).reset_index()
    f["early_weighted_avg"] = np.where(f["w_sum"] > 0, f["ws_sum"] / f["w_sum"].where(f["w_sum"] > 0),
                                       f["early_avg_score"])
    return f.drop(columns=["w_sum", "ws_sum"]), due


def build_dataset(info, reg, vle, sa, ad, include_sensitive=False):
    df = info.copy()
    # Label: 1 = at risk (Withdrawn or Fail), 0 = Pass or Distinction.
    # CHANGED (8): at-risk is now class 1, so recall/precision refer to at-risk students by default.
    df[LABEL] = df["final_result"].isin(["Withdrawn", "Fail"]).astype(int)

    # NEW (9): predict only for students still registered at day 70; students who already left
    # are not the tutor's target and made the problem look easier than it is.
    gone = reg[reg["date_unregistration"] <= CUTOFF_DAY][KEY]
    df = df.merge(gone.assign(_gone=1), on=KEY, how="left")
    df = df[df["_gone"].isna()].drop(columns="_gone")

    vf = vle_features(vle)
    af, due = assessment_features(sa, ad)
    df = df.merge(vf, on=KEY, how="left").merge(af, on=KEY, how="left")
    df = df.merge(due, on=["code_module", "code_presentation"], how="left")

    # CHANGED (10): no activity or no submissions means 0, plus a flag; the notebook used the
    # median, which made the least engaged students look average.
    zero_cols = ["early_total_clicks", "early_active_days", "early_clicks_per_active_day",
                 "early_max_clicks_day", "early_engagement_span", "early_unique_resources",
                 "early_assessments_due", "early_submission_count", "early_late_submissions"]
    df[zero_cols] = df[zero_cols].fillna(0)
    df["has_early_submission"] = (df["early_submission_count"] > 0).astype(int)
    for c in ["early_avg_score", "early_min_score", "early_weighted_avg"]:
        df[c] = df[c].fillna(0)
    df["early_missed_submissions"] = (df["early_assessments_due"] - df["early_submission_count"]).clip(lower=0)

    # CHANGED (11): categories stay as text; encoding is fitted on training data only, in train.py.
    df["imd_band"] = df["imd_band"].fillna("Unknown").astype(str)
    cats = CATEGORICAL + (SENSITIVE if include_sensitive else [])
    for c in cats:
        df[c] = df[c].astype(str)

    features = cats + NUMERIC
    return df[["id_student"] + features + [LABEL]], features


def split(df, test_size=0.2):
    # CHANGED (12): split by student, so one student's enrolments never sit in both train and test.
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=SEED)
    tr_idx, te_idx = next(gss.split(df, groups=df["id_student"]))
    return df.iloc[tr_idx], df.iloc[te_idx]


def main():
    args = parse_args()
    info, reg, vle, sa, ad = load_raw(args.raw_dir)
    df, features = build_dataset(info, reg, vle, sa, ad, args.include_sensitive)
    train, test = split(df, args.test_size)
    # CHANGED (13): no SMOTE; train.py uses class weights instead.

    for name, part in [("train", train), ("test", test)]:
        d = os.path.join(args.out_dir, name)
        os.makedirs(d, exist_ok=True)
        part.drop(columns="id_student").to_csv(os.path.join(d, f"{name}.csv"), index=False)

    summary = {
        "rows": len(df), "train_rows": len(train), "test_rows": len(test),
        "at_risk_rate": round(float(df[LABEL].mean()), 4),
        "features": features, "include_sensitive": args.include_sensitive,
        "cutoff_day": CUTOFF_DAY,
    }
    os.makedirs(os.path.join(args.out_dir, "summary"), exist_ok=True)
    with open(os.path.join(args.out_dir, "summary", "data_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
