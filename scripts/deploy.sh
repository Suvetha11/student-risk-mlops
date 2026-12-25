#!/usr/bin/env bash
# Build and push the images, upload OULAD, create the AWS stacks and start one pipeline run.
# Adapted from the workshop's scripts/deploy.sh (MIT; see THIRD_PARTY_NOTICES.md).
# Changed: stack name, sha256sum (Ubuntu) instead of shasum (macOS), the five raw OULAD files
# instead of complaints.csv, release criteria read from config/release_criteria.yaml, an
# optional MODEL_TYPE for the gate demonstration, and TRAINING_MODE:
#   processing (default)  train.py runs as a Processing job; works on new accounts whose
#                         SageMaker training-job quota is 0
#   training              a SageMaker Training job, as in the workshop (needs training quota)
#
#   bash scripts/deploy.sh v1-lightgbm              # release candidate
#   MODEL_TYPE=dummy bash scripts/deploy.sh v1-gate-check-dummy   # must be rejected by the gate
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "$#" != 1 || ! "$1" =~ ^[A-Za-z0-9][A-Za-z0-9._-]{0,120}$ ]]; then
  echo "Usage: bash scripts/deploy.sh RELEASE_VERSION   (letters, digits, . _ -; new label each run)" >&2
  exit 2
fi
version="$1"
model_type="${MODEL_TYPE:-lightgbm}"
if [[ ! "$model_type" =~ ^(lightgbm|logreg|dummy)$ ]]; then
  echo "MODEL_TYPE must be lightgbm, logreg or dummy." >&2
  exit 2
fi
training_mode="${TRAINING_MODE:-processing}"
case "$training_mode" in
  processing) default_training_type=ml.t3.large ;;
  training) default_training_type=ml.m5.xlarge ;;
  *) echo "TRAINING_MODE must be processing or training." >&2; exit 2 ;;
esac
: "${AWS_PROFILE:?Set AWS_PROFILE to your AWS CLI profile (for example student-risk)}"
: "${AWS_REGION:?Set AWS_REGION (for example us-east-1)}"
: "${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID to your 12-digit AWS account ID}"
export AWS_PAGER=""

stack="${STACK_NAME:-student-risk}"
if [[ ! "$stack" =~ ^[A-Za-z][A-Za-z0-9-]{0,53}$ ]]; then
  echo "Choose a CloudFormation base stack name of at most 54 characters." >&2
  exit 2
fi
assets_stack="$stack-assets"
registry_stack="$stack-registry"
pipeline_stack="$stack-pipeline"
studio_stack="$stack-studio"

raw_files=(studentInfo.csv studentRegistration.csv studentVle.csv studentAssessment.csv assessments.csv)
for name in "${raw_files[@]}"; do
  if [[ ! -s "data/raw/$name" ]]; then
    echo "Missing data/raw/$name. Download OULAD and copy the five CSV files into data/raw/." >&2
    exit 2
  fi
done
python=${PYTHON:-python3}
if ! "$python" -c 'import yaml' 2>/dev/null; then
  echo "PyYAML is missing. Activate the project environment first: source .venv/bin/activate" >&2
  exit 2
fi

account=$(aws sts get-caller-identity --query Account --output text)
if [[ "$account" != "$AWS_ACCOUNT_ID" ]]; then
  echo "AWS caller account does not match AWS_ACCOUNT_ID." >&2
  exit 2
fi
docker info >/dev/null

# Storage, image repository and job role first: everything else refers to them.
aws cloudformation deploy --template-file bootstrap.yaml --stack-name "$assets_stack" \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset

asset_output() {
  aws cloudformation describe-stacks --stack-name "$assets_stack" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text
}

bucket=$(asset_output ArtifactBucket)
repository_uri=$(asset_output ImageRepositoryUri)
repository_name="${repository_uri#*/}"
job_role=$(asset_output TrainingRoleArn)
aws cloudformation deploy --template-file studio.yaml --stack-name "$studio_stack" \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
  --parameter-overrides "WorkshopStackName=$stack" "ArtifactBucket=$bucket"
aws ecr get-login-password | docker login --username AWS --password-stdin "${repository_uri%%/*}"

publish_image() {
  local target="$1" tag="$2" details digest media_type
  # ECR serves the stored manifest as-is when SageMaker pulls by digest.
  docker buildx build --platform linux/amd64 --provenance=false --sbom=false \
    --target "$target" --tag "$repository_uri:$tag" \
    --output type=registry,oci-mediatypes=false . >&2 || return
  details=$(aws ecr describe-images --repository-name "$repository_name" \
    --image-ids "imageTag=$tag" --query 'imageDetails[0].[imageDigest,imageManifestMediaType]' \
    --output text) || return
  IFS=$'\t' read -r digest media_type <<< "$details"
  if [[ ! "$digest" =~ ^sha256:[0-9a-f]{64}$ || "$media_type" != application/vnd.docker.distribution.manifest.v2+json ]]; then
    printf 'Unexpected ECR manifest for %s (%s, %s). Rebuild with a fresh release label.\n' \
      "$tag" "$digest" "$media_type" >&2
    return 1
  fi
  printf '%s@%s\n' "$repository_uri" "$digest"
}
training_image=$(publish_image training "train-$version")
serving_image=$(publish_image serving "serve-$version")

# The raw files go under a fingerprint of their contents, so unchanged data is never uploaded twice
# and every pipeline run records exactly which data it used.
data_digest=$(cd data/raw && sha256sum "${raw_files[@]}" | sha256sum | cut -c1-64)
raw_uri="s3://$bucket/raw-data/$data_digest/"
include=()
for name in "${raw_files[@]}"; do include+=(--include "$name"); done
aws s3 sync data/raw "$raw_uri" --exclude '*' "${include[@]}" --only-show-errors

definition=$(mktemp "${TMPDIR:-/tmp}/student-risk-pipeline.XXXXXX")
trap 'rm -f -- "$definition"' EXIT
"$python" scripts/pipeline-definition.py "$bucket" "$raw_uri" "$training_image" \
  "$serving_image" "$job_role" "$registry_stack" "$version" \
  "${TRAINING_INSTANCE_TYPE:-$default_training_type}" \
  "${PROCESSING_INSTANCE_TYPE:-ml.t3.medium}" \
  "${SERVING_INSTANCE_TYPE:-ml.t2.medium}" \
  config/release_criteria.yaml "$training_mode" > "$definition"
definition_digest=$(sha256sum "$definition" | cut -d ' ' -f 1)
definition_key="pipelines/$version/$definition_digest.json"
aws s3 cp "$definition" "s3://$bucket/$definition_key" --only-show-errors
aws cloudformation deploy --template-file registry.yaml --stack-name "$registry_stack" \
  --no-fail-on-empty-changeset
aws cloudformation deploy --template-file pipeline.yaml --stack-name "$pipeline_stack" \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
  --parameter-overrides "ArtifactBucket=$bucket" "DefinitionKey=$definition_key" \
  "JobRoleArn=$job_role" "PackageGroup=$registry_stack" "ImageRepositoryName=$repository_name"

printf 'Studio domain: %s\nStudio profile: model-approver\nPipeline: %s\nModel type: %s\nTraining: %s job\n' \
  "$studio_stack" "$pipeline_stack" "$model_type" "$training_mode"
aws sagemaker start-pipeline-execution --pipeline-name "$pipeline_stack" \
  --pipeline-execution-description "Candidate $version ($model_type)" \
  --pipeline-parameters "Name=ModelType,Value=$model_type" \
  --query PipelineExecutionArn --output text
