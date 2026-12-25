"""Fabricated data in the same shape as the OULAD files, for tests and CI.

NEW file. No real student data: every value is generated from a random seed.
    python tests/synthetic_oulad.py --out data/synthetic/oulad_raw --students 1500
"""
import argparse
import os

import numpy as np
import pandas as pd

MODULES = ["AAA", "BBB", "CCC"]
PRESENTATIONS = ["2013J", "2014J"]
DEADLINES = [20, 50, 90]          # three coursework deadlines; the exam has no date, as in OULAD


def make_raw(n_students=1500, seed=7):
    rng = np.random.default_rng(seed)
    info, reg, vle, sa = [], [], [], []
    assessments, aid = [], 1000
    for m in MODULES:
        for p in PRESENTATIONS:
            for d in DEADLINES:
                assessments.append([m, p, aid, "TMA", d, 25.0]); aid += 1
            assessments.append([m, p, aid, "Exam", np.nan, 100.0]); aid += 1
    ad = pd.DataFrame(assessments, columns=["code_module", "code_presentation", "id_assessment",
                                            "assessment_type", "date", "weight"])

    for sid in range(1, n_students + 1):
        n_enrol = 2 if rng.random() < 0.25 else 1
        for m in rng.choice(MODULES, size=n_enrol, replace=False):
            p = rng.choice(PRESENTATIONS)
            e = rng.random()                                   # hidden engagement level
            at_risk = rng.random() < 1 / (1 + np.exp(14 * (e - 0.45)))
            result = (rng.choice(["Withdrawn", "Fail"]) if at_risk
                      else rng.choice(["Pass", "Distinction"], p=[0.8, 0.2]))
            info.append([m, p, sid, rng.choice(["M", "F"]), rng.choice(["Region A", "Region B", "Region C"]),
                         rng.choice(["A Level", "HE Qualification", "Lower Than A Level"]),
                         rng.choice(["0-10%", "10-20", "20-30%", "30-40%", "90-100%", None]),
                         rng.choice(["0-35", "35-55", "55<="]), int(rng.integers(0, 3)),
                         int(rng.choice([30, 60, 120])), rng.choice(["N", "Y"], p=[0.9, 0.1]), result])
            unreg = np.nan
            if result == "Withdrawn":
                unreg = 30 if rng.random() < 0.3 else 110     # some leave before day 70
            reg.append([m, p, sid, -20, unreg])
            days = rng.choice(np.arange(-10, 120), size=int(3 + 45 * e), replace=False)
            for d in days:
                for site in rng.choice(np.arange(1, 60), size=int(rng.integers(1, 4)), replace=False):
                    vle.append([m, p, sid, int(site), int(d), int(1 + rng.poisson(1 + 5 * e))])
            for row in ad[(ad.code_module == m) & (ad.code_presentation == p) & ad.date.notna()].itertuples():
                if rng.random() < 0.15 + 0.85 * e:
                    late = rng.random() > e
                    submitted = int(row.date + (rng.integers(1, 10) if late else -rng.integers(0, 5)))
                    score = float(np.clip(rng.normal(35 + 50 * e, 10), 0, 100))
                    sa.append([row.id_assessment, sid, submitted, 0, round(score)])

    return {
        "studentInfo.csv": pd.DataFrame(info, columns=[
            "code_module", "code_presentation", "id_student", "gender", "region", "highest_education",
            "imd_band", "age_band", "num_of_prev_attempts", "studied_credits", "disability", "final_result"]),
        "studentRegistration.csv": pd.DataFrame(reg, columns=[
            "code_module", "code_presentation", "id_student", "date_registration", "date_unregistration"]),
        "studentVle.csv": pd.DataFrame(vle, columns=[
            "code_module", "code_presentation", "id_student", "id_site", "date", "sum_click"]),
        "studentAssessment.csv": pd.DataFrame(sa, columns=[
            "id_assessment", "id_student", "date_submitted", "is_banked", "score"]),
        "assessments.csv": ad,
    }


def write_raw(out_dir, **kwargs):
    os.makedirs(out_dir, exist_ok=True)
    for name, df in make_raw(**kwargs).items():
        df.to_csv(os.path.join(out_dir, name), index=False)
    return out_dir


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", default="data/synthetic/oulad_raw")
    a.add_argument("--students", type=int, default=1500)
    args = a.parse_args()
    print("written to", write_raw(args.out, n_students=args.students))
