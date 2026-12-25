"""Release gate: decide whether a model may be registered.

NEW file. The SageMaker pipeline applies the same thresholds in its ConditionStep;
this module lets you run the identical check locally and in CI.

    python src/ml/gate.py --evaluation reports/evaluation.json --criteria config/release_criteria.yaml
Exit code 0 = PASS (may be registered), 1 = REJECTED.
"""
import argparse
import json
import sys

import yaml


def load_criteria(path):
    with open(path) as fh:
        return yaml.safe_load(fh)["criteria"]


def passes(metrics, criteria):
    """Return (passed, reasons). metrics: {"at_risk_recall": 0.8, ...} or the evaluation.json shape."""
    reasons = []
    for name, rule in criteria.items():
        value = metrics.get(name)
        if isinstance(value, dict):
            value = value.get("value")
        if value is None:
            reasons.append(f"{name}: missing from evaluation")
        elif value < rule["min"]:
            reasons.append(f"{name}: {value:.4f} is below the minimum {rule['min']}")
    return (not reasons), reasons


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluation", required=True)
    p.add_argument("--criteria", default="config/release_criteria.yaml")
    args = p.parse_args()

    with open(args.evaluation) as fh:
        report = json.load(fh)
    ok, reasons = passes(report["metrics"], load_criteria(args.criteria))
    model = f"{report.get('model_type', '?')} ({report.get('training_job', '?')})"
    if ok:
        print(f"PASS: {model} meets every release criterion and may be registered.")
        sys.exit(0)
    print(f"REJECTED: {model} will not be registered.")
    for r in reasons:
        print(f"  - {r}")
    sys.exit(1)


if __name__ == "__main__":
    main()
