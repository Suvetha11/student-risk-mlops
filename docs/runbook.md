# Runbook: build, release, deploy, roll back and clean up (Part A)

Everything runs from **Ubuntu (WSL 2)** in `~/code/student-risk-mlops`, using the AWS CLI profile
`student-risk` and the `us-east-1` Region. The flow follows the SageMaker AI signal-to-action workshop
(see `THIRD_PARTY_NOTICES.md`), adapted to the student-risk use case.

```
laptop: scripts/deploy.sh ──► ECR images + S3 data ──► SageMaker pipeline
        PrepareData → TrainModel → EvaluateModel → CheckReleaseCriteria ─┬─► RegisterCandidate (PendingManualApproval)
                                                                          └─► RejectBelowThreshold (Fail)
Studio: a person reviews the evaluation and approves one version
GitHub Actions (OIDC, no keys): Deploy approved model ──► real-time endpoint ──► signed test request + unsigned request refused
```

## 0. One-time laptop setup

| Tool | Check |
|---|---|
| WSL 2 with Ubuntu | `wsl -l -v` in PowerShell shows Ubuntu, version 2 |
| Docker Desktop, WSL integration on for Ubuntu | `docker info --format '{{.ServerVersion}}'` and `docker buildx version` |
| AWS CLI v2.32 or later | `aws --version` |
| uv and Python 3.14 | `uv python list --only-installed` |
| Repository cloned inside Ubuntu, OULAD in `data/raw/` | `ls data/raw` lists the five CSV files |

Create the Python environment (needed for the tests and by `deploy.sh`):

```bash
cd ~/code/student-risk-mlops
sudo apt install -y libgomp1      # OpenMP library that LightGBM needs
uv venv -p 3.14 .venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

Settings: copy `.env.example` to `.env` and put your 12-digit account ID in `AWS_ACCOUNT_ID`, then load it
in every new terminal:

```bash
source .venv/bin/activate
set -a; source .env; set +a
aws login --profile student-risk --remote      # short-lived credentials, no access keys
aws sts get-caller-identity                     # must show user/suvetha-admin
```

## 1. Local checks (free)

```bash
pytest -v                          # 66 tests on fabricated data (25 Part A, 41 Part B), including the gate rejecting a dummy model
bash scripts/smoke-containers.sh   # builds both images; prepare -> train -> evaluate -> serve on fabricated data
```

Optional: the same steps on the real OULAD files, inside the training image:

```bash
mkdir -p artifacts/processed artifacts/model
docker run --rm --network none --entrypoint python \
  -v "$PWD/data/raw:/opt/ml/processing/input:ro" -v "$PWD/artifacts/processed:/opt/ml/processing/output" \
  student-risk:ci-training /opt/program/prepare.py
docker run --rm --network none -e MODEL_VERSION=local-check \
  -v "$PWD/artifacts/processed/train:/opt/ml/input/data/train:ro" -v "$PWD/artifacts/model:/opt/ml/model" \
  student-risk:ci-training train
```

## 2. Release v1 in the cloud

Before the first run, check that **SageMaker AI → Domains** is empty (delete any earlier quick-setup domain).

```bash
bash scripts/deploy.sh v1-lightgbm
```

Training runs as a **Processing job** by default (`TRAINING_MODE=processing`), because new AWS accounts
often have a SageMaker *training-job* quota of 0 while Processing jobs are allowed. Check with:

```bash
aws service-quotas list-service-quotas --service-code sagemaker \
  --query 'Quotas[?Value>`0` && contains(QuotaName,`training job usage`)].[QuotaName,Value]' --output table
```

If that lists `ml.m5.xlarge`, you can use a real Training job instead: `TRAINING_MODE=training`.
Both run the same image and `train.py` and produce the same `model.tar.gz`.

The script creates the stacks `student-risk-assets` (S3, ECR, job role), `student-risk-studio`,
`student-risk-registry` and `student-risk-pipeline`, pushes the two images, uploads OULAD once, and
prints a **pipeline execution ARN**. A run takes about 10–20 minutes.

Watch it in **SageMaker AI → Studio → Open Studio** (profile `model-approver`) → **Pipelines →
student-risk-pipeline → Executions**.

Find the registered version:

```bash
execution_arn='<pipeline execution ARN printed by deploy.sh>'
package_arn=$(aws sagemaker list-pipeline-execution-steps --pipeline-execution-arn "$execution_arn" \
  --query "PipelineExecutionSteps[?StepName=='RegisterCandidate' && StepStatus=='Succeeded'].Metadata.RegisterModel.Arn | [0]" \
  --output text) && echo "$package_arn"
```

## 3. Show the gate rejecting a weak model

Start the same pipeline with the `dummy` model (it guesses at random):

```bash
aws sagemaker start-pipeline-execution --pipeline-name student-risk-pipeline \
  --pipeline-execution-description "Gate check: dummy model" \
  --pipeline-parameters Name=ModelType,Value=dummy --query PipelineExecutionArn --output text
```

Expected: `CheckReleaseCriteria` takes the false branch, `RejectBelowThreshold` fails the run, and no
new version appears in the registry. The local equivalent is
`pytest -v -k failing_model_is_rejected`.

## 4. Review and approve

In Studio: **Models → Registered models → student-risk-registry** → the new version → **Evaluate**
(the evaluation report) → **Deploy card → Pending Approval → Approved**. Or from the CLI:

```bash
aws sagemaker update-model-package --model-package-arn "$package_arn" \
  --model-approval-status Approved --approval-description "Release criteria met; evaluation reviewed"
```

## 5. GitHub deployment access (once)

GitHub Actions signs in to AWS with OIDC. Find the repository's OIDC subject (repositories created after
July 2026 include the owner and repository IDs):

```bash
github_subject=$(curl -s https://api.github.com/repos/Suvetha11/student-risk-mlops | python3 -c \
  'import json,sys; r=json.load(sys.stdin); print(f"repo:{r["owner"]["login"]}@{r["owner"]["id"]}/{r["name"]}@{r["id"]}:ref:refs/heads/main")')
echo "$github_subject"
bash scripts/setup-github-iam.sh "$github_subject"
```

In GitHub: **Settings → Secrets and variables → Actions → Variables**, add from the printed outputs:

| Variable | Output |
|---|---|
| `AWS_DEPLOY_ROLE_ARN` | `GitHubDeployRoleArn` |
| `AWS_MODEL_EXECUTION_ROLE_ARN` | `ModelExecutionRoleArn` |
| `AWS_REGION` | `AwsRegion` |
| `AWS_ACCOUNT_ID` | `AwsAccountId` |
| `STACK_NAME` | `StackName` |

These are variables, not secrets: none of them is a credential.

## 6. Deploy the approved version

GitHub → **Actions → Deploy approved model → Run workflow**, branch `main`, paste `$package_arn`,
leave `rollback_demo` unchecked. The job refuses anything not `Approved`, creates the endpoint
`student-risk` (about 10 minutes), sends `events/student.json` with signed credentials and checks
`modelVersion`, then shows that an unsigned request is refused (HTTP 403).

Call it yourself:

```bash
aws sagemaker-runtime invoke-endpoint --endpoint-name student-risk --content-type application/json \
  --body fileb://events/student.json /dev/stdout
curl -s -X POST -H 'Content-Type: application/json' --data-binary @events/student.json \
  https://runtime.sagemaker.us-east-1.amazonaws.com/endpoints/student-risk/invocations   # refused: no credentials
```

## 7. Rollback drill (optional)

```bash
bash scripts/deploy.sh v2-lightgbm     # new release label; same model code
```

Approve the new version, then run **Deploy approved model** with its ARN and `rollback_demo` checked.
SageMaker shifts traffic to v2 with a blue/green update; a CloudWatch alarm deliberately trips,
SageMaker returns traffic to v1, and the job confirms the endpoint answers `v1-lightgbm` again.

## 8. Stop costs after each session

The endpoint is billed every hour it exists. Delete it when you finish; redeploy it from GitHub Actions
when you need it again.

```bash
aws cloudformation delete-stack --stack-name student-risk
aws cloudformation wait stack-delete-complete --stack-name student-risk
```

## 9. Final clean-up (after the evidence and video are recorded)

```bash
aws cloudformation delete-stack --stack-name student-risk && aws cloudformation wait stack-delete-complete --stack-name student-risk
aws cloudformation delete-stack --stack-name student-risk-studio && aws cloudformation wait stack-delete-complete --stack-name student-risk-studio
aws cloudformation delete-stack --stack-name student-risk-pipeline && aws cloudformation wait stack-delete-complete --stack-name student-risk-pipeline
for arn in $(aws sagemaker list-model-packages --model-package-group-name student-risk-registry \
    --query 'ModelPackageSummaryList[].ModelPackageArn' --output text); do
  aws sagemaker delete-model-package --model-package-name "$arn"
done
aws cloudformation delete-stack --stack-name student-risk-registry && aws cloudformation wait stack-delete-complete --stack-name student-risk-registry
aws cloudformation delete-stack --stack-name student-risk-github-iam && aws cloudformation wait stack-delete-complete --stack-name student-risk-github-iam
aws cloudformation delete-stack --stack-name student-risk-guardrail && aws cloudformation wait stack-delete-complete --stack-name student-risk-guardrail
bucket=$(aws cloudformation describe-stacks --stack-name student-risk-assets \
  --query "Stacks[0].Outputs[?OutputKey=='ArtifactBucket'].OutputValue | [0]" --output text) && echo "$bucket"
aws s3 rm "s3://$bucket" --recursive
aws cloudformation delete-stack --stack-name student-risk-assets && aws cloudformation wait stack-delete-complete --stack-name student-risk-assets
```

If the Studio stack fails to delete because its VPC still has security groups, follow the workshop's
`docs/costing.md` ("If the Studio VPC has dependencies").
