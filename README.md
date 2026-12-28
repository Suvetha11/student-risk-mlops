# Deploying an Early Student-Risk Prediction Model on AWS with MLOps and Safe Foundation Model Integration

A LightGBM model trained on the Open University Learning Analytics Dataset (OULAD) flags students who are likely to fail or withdraw, using what is known by day 70 of a module. **Part A** puts the model through an automated SageMaker pipeline, a release gate, a model registry with human approval and a separate CI/CD deployment to an authenticated endpoint with automatic rollback. **Part B** adds a foundation model that drafts a supportive outreach note for the tutor, with personal data masked first by Amazon Bedrock Guardrails and every draft checked before a tutor sees it.

| Document | What it covers |
| --- | --- |
| [Technical decision note](docs/268410E_Technical_Decision_Note.pdf) | The one-page note on design, release criteria, safety, failure handling and rollback, with appendices |
| [Runbook](docs/runbook.md) | Part A step by step: setup, release, gate test, approval, deployment, rollback drill, clean-up |
| [Part B guide](docs/part-b.md) | The tutor note app, the guardrail policy and how to run every Part B test |
| [Evidence document](docs/evidence/Evidence_Document.pdf) | 80 screenshots in order, each with a short note |
| Demo video | [Watch the demo video](https://youtu.be/PASTE-YOUR-ID-HERE) |

## Architecture

![Architecture diagram](docs/architecture.png)

- **AWS (us-east-1):** CloudFormation builds everything. A SageMaker pipeline prepares the data, trains and evaluates the model, and registers it only if it passes the release criteria. A reviewer approves the version in SageMaker Studio. The endpoint accepts only signed requests.
- **GitHub:** CI runs the tests, a container test and a secret scan on every push. A separate, manual workflow deploys an approved model through OIDC, with no AWS keys stored in GitHub.
- **Tutor note app:** gets a prediction from the endpoint, masks the tutor's notes with Bedrock Guardrails, asks Gemini for a JSON draft, validates it and checks it again before a tutor reviews it.

The numbered steps in the diagram are explained in Appendix A of the [decision note](docs/268410E_Technical_Decision_Note.pdf).

## Release criteria

A model is registered only if it passes all three minimums on a held-out test set split by student. The reasons are in [config/release_criteria.yaml](config/release_criteria.yaml) and Appendix B of the decision note.

| Metric | Minimum | LightGBM (deployed) | Dummy model |
| --- | --- | --- | --- |
| At-risk recall | 0.72 | 0.774 | 0.420 |
| Macro-F1 | 0.72 | 0.752 | 0.507 |
| ROC-AUC | 0.80 | 0.842 | 0.507 |
| Result |  | Registered, then approved | Rejected by the gate |

## Repository layout

| Path | What it holds |
| --- | --- |
| `src/ml/` | Data preparation, training, evaluation, the release gate (`gate.py`) and the serving code |
| `src/app/tutor_note.py` | The tutor note app: masking, prompt, model call, validation, safety checks, fallback |
| `config/release_criteria.yaml` | The three release thresholds and why they were chosen |
| `tests/` | 66 tests on fabricated data (25 for Part A, 41 for Part B), run in CI |
| `Dockerfile` | One file with a training image and a serving image |
| `bootstrap.yaml`, `studio.yaml`, `registry.yaml`, `pipeline.yaml` | CloudFormation for S3 and ECR, Studio, the model registry and the pipeline |
| `template.yaml`, `github-deploy-iam.yaml`, `guardrail.yaml` | CloudFormation for the endpoint, the GitHub OIDC role and the Bedrock guardrail |
| `scripts/` | `deploy.sh`, `deploy-approved.sh`, `setup-github-iam.sh`, `deploy-guardrail.sh`, `smoke-containers.sh`, `pipeline-definition.py` |
| `.github/workflows/` | `ci.yml` (every push) and `deploy-approved.yml` (manual deployment) |
| `data/synthetic/`, `events/` | Fabricated tutor notes and example requests. No real people. |
| `docs/` | Architecture diagram, decision note, runbook, Part B guide, evidence document |
| `.env.example` | Example settings with dummy values |
| `THIRD_PARTY_NOTICES.md` | Every file adapted from the course workshops, what changed, and the MIT licences |

## Data

OULAD, CC BY 4.0. Download it from the Open University and place `studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `studentAssessment.csv` and `assessments.csv` in `data/raw/`. The data is not committed to this repository; `deploy.sh` uploads it to a private S3 bucket.

## Quick start

You need WSL 2 (Ubuntu) or Linux, Docker Desktop with WSL integration, AWS CLI v2.32 or later, uv with Python 3.14, and an AWS account in us-east-1. Part B also needs a Gemini API key.

```bash
# once
sudo apt install -y libgomp1
uv venv -p 3.14 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
cp .env.example .env            # then fill in AWS_ACCOUNT_ID and the other values

# every new terminal
source .venv/bin/activate
set -a; source .env; set +a
aws login --profile student-risk --remote

# local checks (free)
pytest -v
bash scripts/smoke-containers.sh
```

**Part A:** `bash scripts/deploy.sh v1-lightgbm` builds the stacks and runs the pipeline. Approve the version in Studio, run `scripts/setup-github-iam.sh` once, add the five GitHub variables, then run the **Deploy approved model** workflow with the approved package ARN. Full steps are in the [runbook](docs/runbook.md).

**Part B:**

```bash
bash scripts/deploy-guardrail.sh
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --show-masked
```

The other Part B runs (invalid output, unsafe output, harsh notes, prompt injection, timeout, model failure) are in the [Part B guide](docs/part-b.md).

## Secrets handling

- No credentials, keys or passwords are stored in this repository.
- AWS access on the laptop comes from `aws login`, which gives short-lived credentials stored outside the repository.
- GitHub Actions signs in to AWS through an OIDC role with short-lived credentials. The five GitHub variables it uses are not secrets.
- The Gemini API key is typed into a hidden prompt and saved only in `.env`, which Git ignores. `.env.example` shows the variables with dummy values.
- gitleaks scans every commit (pre-commit hook) and every push (CI job `secret-scan`).
- The AWS account ID and IAM user ID are covered in every screenshot in the evidence document.

## Reused code and prior work

The Part A deployment structure is adapted from the [SageMaker AI signal-to-action workshop](https://github.com/rav94/sagemaker-ai-signal-to-action-workshop) and the Part B model-calling pattern from the [AI signal insight action workshop](https://github.com/rav94/ai-signal-insight-action-workshop), both MIT licensed. Every adapted file says so in its header, and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) lists each file and what changed.

The data preparation and LightGBM model build on an earlier use case I developed on OULAD. This project adds the release criteria and gate, the pipeline, the model registry and approval, CI/CD, the endpoint checks, the rollback drill and the guarded foundation model app. Appendix G of the [decision note](docs/268410E_Technical_Decision_Note.pdf) lists my own contributions in detail.

## Clean-up

The endpoint costs money every hour, so it is deleted after each session:

```bash
aws cloudformation delete-stack --stack-name student-risk
aws cloudformation wait stack-delete-complete --stack-name student-risk
```

The final clean-up of every stack, the registry versions and the S3 bucket is in section 9 of the [runbook](docs/runbook.md).
