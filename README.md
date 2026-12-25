# Early student-risk prediction with AI-assisted tutor notes

Applied AI Deployment assessment. A LightGBM model trained on OULAD flags students at risk of failing or
withdrawing after the first 10 weeks; Amazon Bedrock drafts a supportive outreach note for the tutor to review.

> Sections marked TODO are filled in as the project is built.

## Architecture
TODO: `docs/architecture.png` and a short description.

## Repository layout
| Path | Contents |
| --- | --- |
| `src/ml/` | Data preparation, training, evaluation, release gate, endpoint code |
| `config/release_criteria.yaml` | Release thresholds and their justification |
| `tests/` | Tests on fabricated data (run in CI) |
| `data/synthetic/` | Fabricated test data, including fake tutor notes. No real personal data. |
| `pipeline/` | TODO: SageMaker pipeline, deployment and verification scripts |
| `src/app/` | TODO: foundation model app (masking, validation, guardrails, fallbacks) |
| `docs/` | Diagram, decision note, evidence |


## Data
Open University Learning Analytics Dataset (OULAD), CC BY 4.0. Download it from the Open University and place
`studentInfo.csv`, `studentRegistration.csv`, `studentVle.csv`, `studentAssessment.csv` and `assessments.csv`
in `data/raw/`. The data is not committed to this repository.

## Run locally (Windows)
```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
pytest -v
python src/ml/prepare.py --raw-dir data/raw --out-dir data/processed
python src/ml/train.py --model-type lightgbm --train-dir data/processed/train --model-dir models/lightgbm
python src/ml/evaluate.py --model-dir models/lightgbm --test-dir data/processed/test --out-dir reports/lightgbm
python src/ml/gate.py --evaluation reports/lightgbm/evaluation.json
```

## Secrets handling
- No credentials, keys or passwords are stored in this repository.
- AWS credentials come from the AWS CLI (`aws login` or `aws configure`), stored outside the repository.
- GitHub Actions signs in to AWS through an OIDC role with short-lived credentials; no AWS keys are stored in GitHub.
- Amazon Bedrock is called with IAM permissions; there is no API key.
- Settings are read from environment variables. `.env` is ignored by Git; `.env.example` shows the variables with dummy values.
- gitleaks scans every commit (pre-commit hook) and every push (CI job `secret-scan`).

## Prior work
The early student-risk model builds on an existing use case I developed earlier (data preparation and LightGBM model on OULAD). This project adds the deployment pipeline, release gate, model registry, CI/CD, endpoint and the foundation model integration.

## Evidence
TODO: links to screenshots and logs in `docs/evidence/`, and the demo video.

## Clean-up
TODO: resources deleted after the evidence was captured.
