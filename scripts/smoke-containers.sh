#!/usr/bin/env bash
# Build both images and run the whole pipeline locally on fabricated data:
# prepare -> train -> evaluate -> serve -> one good request and one bad request.
# Adapted from the workshop's scripts/smoke-containers.sh (MIT; see THIRD_PARTY_NOTICES.md).
# Changed: synthetic OULAD-shaped data instead of complaints.csv, a prepare step, the
# student-risk request and response checks. Needs Docker only; no AWS access, no cost.
set -euo pipefail
cd "$(dirname "$0")/.."

scratch=$(mktemp -d "${TMPDIR:-/tmp}/student-risk-container-check.XXXXXX")
scratch=$(cd "$scratch" && pwd -P)
container=""
cleanup() {
  if [[ -n "$container" ]]; then
    docker stop "$container" >/dev/null 2>&1 || true
  fi
  # Files written by the containers belong to root; remove them from inside a container.
  docker run --rm --entrypoint sh --mount "type=bind,source=$scratch,target=/scratch" \
    student-risk:ci-training -c 'rm -rf /scratch/*' >/dev/null 2>&1 || true
  rm -rf -- "$scratch"
}
trap cleanup EXIT

training_image=student-risk:ci-training
serving_image=student-risk:ci-serving
for target in training serving; do
  docker build --platform linux/amd64 --provenance=false --sbom=false \
    --target "$target" -t "student-risk:ci-$target" .
done
mkdir -p "$scratch/raw" "$scratch/processed" "$scratch/model" "$scratch/archive" "$scratch/evaluation"

echo "1/5 Fabricated OULAD-shaped data"
docker run --rm --platform linux/amd64 --entrypoint python \
  --mount "type=bind,source=$PWD/tests,target=/opt/tests,readonly" \
  --mount "type=bind,source=$scratch/raw,target=/out" \
  "$training_image" /opt/tests/synthetic_oulad.py --out /out --students 1500

echo "2/5 PrepareData (as the Processing job runs it)"
docker run --rm --platform linux/amd64 --network none --entrypoint python \
  --mount "type=bind,source=$scratch/raw,target=/opt/ml/processing/input,readonly" \
  --mount "type=bind,source=$scratch/processed,target=/opt/ml/processing/output" \
  "$training_image" /opt/program/prepare.py \
  --raw-dir /opt/ml/processing/input --out-dir /opt/ml/processing/output

echo "3/5 TrainModel, both ways the pipeline can run it"
# As a Training job (TRAINING_MODE=training): SageMaker starts the image with "train".
docker run --rm --platform linux/amd64 --network none \
  --mount "type=bind,source=$scratch/processed/train,target=/opt/ml/input/data/train,readonly" \
  --mount "type=bind,source=$scratch/model,target=/opt/ml/model" \
  --env MODEL_VERSION=ci-smoke --env MODEL_TYPE=lightgbm \
  "$training_image" train
# As a Processing job (TRAINING_MODE=processing, the default): train.py writes model.tar.gz itself.
docker run --rm --platform linux/amd64 --network none --entrypoint python \
  --mount "type=bind,source=$scratch/processed/train,target=/opt/ml/processing/train,readonly" \
  --mount "type=bind,source=$scratch/archive,target=/opt/ml/processing/model" \
  --env MODEL_VERSION=ci-smoke --env MODEL_TYPE=lightgbm \
  "$training_image" /opt/program/train.py --train-dir /opt/ml/processing/train \
  --model-dir /opt/ml/processing/work --archive /opt/ml/processing/model/model.tar.gz

echo "4/5 EvaluateModel (as the Processing job runs it), on the archive from the Processing-job training"
docker run --rm --platform linux/amd64 --network none --entrypoint python \
  --mount "type=bind,source=$scratch/archive,target=/opt/ml/processing/model,readonly" \
  --mount "type=bind,source=$scratch/processed/test,target=/opt/ml/processing/test,readonly" \
  --mount "type=bind,source=$scratch/evaluation,target=/opt/ml/processing/evaluation" \
  "$training_image" /opt/program/evaluate.py \
  --model-dir /opt/ml/processing/model --test-dir /opt/ml/processing/test \
  --out-dir /opt/ml/processing/evaluation

echo "5/5 Serving container"
container=$(docker run --rm --platform linux/amd64 -d -p 127.0.0.1::8080 \
  --mount "type=bind,source=$scratch/model,target=/opt/ml/model,readonly" \
  "$serving_image" serve)
address=$(docker port "$container" 8080/tcp | head -n 1)
url="http://$address"
for attempt in {1..30}; do
  if curl -fsS --max-time 2 "$url/ping" > "$scratch/ping.json" 2>/dev/null; then
    break
  fi
  sleep 1
done
if [[ ! -s "$scratch/ping.json" ]]; then
  docker logs "$container" >&2 || true
  echo "Serving container did not become healthy." >&2
  exit 1
fi

curl -fsS --max-time 5 -H 'Content-Type: application/json' \
  --data-binary @events/student.json "$url/invocations" > "$scratch/prediction.json"
rejected_status=$(curl -sS --max-time 5 -o "$scratch/rejected.json" -w '%{http_code}' \
  -H 'Content-Type: application/json' --data-binary @events/student-invalid.json \
  "$url/invocations")
test "$rejected_status" = 400

python3 - "$scratch" <<'PY'
import json
import sys
from pathlib import Path

out = Path(sys.argv[1])
health = json.loads((out / "ping.json").read_text())
body = json.loads((out / "prediction.json").read_text())
error = json.loads((out / "rejected.json").read_text())
report = json.loads((out / "evaluation" / "evaluation.json").read_text())

assert health == {"status": "ok"}, health
assert body["modelVersion"] == "ci-smoke", body
p = body["predictions"][0]
assert 0 <= p["risk_probability"] <= 1 and isinstance(p["at_risk"], bool), p
assert len(p["top_factors"]) <= 3, p
assert "between 0 and 100" in error.get("error", ""), error
assert report["modelVersion"] == "ci-smoke" and report["test_rows"] > 0, report
assert all(0 <= m["value"] <= 1 for m in report["metrics"].values()), report
print(json.dumps({"prediction": p, "rejected": error, "metrics": report["metrics"]}, indent=2))
print("Container contract passed: prepare, train, evaluate, health, versioned prediction, HTTP 400 for bad input.")
PY
