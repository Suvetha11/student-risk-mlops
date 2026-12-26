#!/usr/bin/env bash
# Create or update the Bedrock guardrail for the tutor-note app (Part B), then write its ID and
# numbered version into .env. Costs nothing until the guardrail is used (pay per text checked).
#   bash scripts/deploy-guardrail.sh
set -euo pipefail
cd "$(dirname "$0")/.."

: "${AWS_PROFILE:?Set AWS_PROFILE to your AWS CLI profile (for example student-risk)}"
: "${AWS_REGION:?Set AWS_REGION (for example us-east-1)}"
: "${AWS_ACCOUNT_ID:?Set AWS_ACCOUNT_ID to your 12-digit AWS account ID}"
export AWS_PAGER=""

stack="${STACK_NAME:-student-risk}-guardrail"
account=$(aws sts get-caller-identity --query Account --output text)
if [[ "$account" != "$AWS_ACCOUNT_ID" ]]; then
  echo "AWS caller account does not match AWS_ACCOUNT_ID." >&2
  exit 2
fi

aws cloudformation deploy --template-file guardrail.yaml --stack-name "$stack" \
  --no-fail-on-empty-changeset --parameter-overrides "PolicyRevision=${GUARDRAIL_POLICY_REVISION:-1}"

output() {
  aws cloudformation describe-stacks --stack-name "$stack" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue | [0]" --output text
}
guardrail_id=$(output GuardrailId)
guardrail_version=$(output GuardrailVersion)
if [[ -z "$guardrail_id" || "$guardrail_id" == None || ! "$guardrail_version" =~ ^[0-9]+$ ]]; then
  echo "Guardrail outputs are missing from $stack." >&2
  exit 1
fi

if [[ -f .env ]]; then
  for pair in "GUARDRAIL_ID=$guardrail_id" "GUARDRAIL_VERSION=$guardrail_version"; do
    key="${pair%%=*}"
    if grep -q "^$key=" .env; then
      sed -i "s|^$key=.*|$pair|" .env
    else
      echo "$pair" >> .env
    fi
  done
  echo "Updated .env. Reload it with:  set -a; source .env; set +a"
fi
printf 'Guardrail stack: %s\nGUARDRAIL_ID=%s\nGUARDRAIL_VERSION=%s\n' "$stack" "$guardrail_id" "$guardrail_version"
