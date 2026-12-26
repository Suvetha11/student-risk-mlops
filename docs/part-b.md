# Part B: tutor outreach notes with Amazon Bedrock

The tutor-note app turns a student-risk prediction plus the tutor's own notes into a short, supportive
outreach draft. The tutor always reviews the draft; nothing is sent to a student automatically.

```
prediction (endpoint or saved file) + tutor notes (fabricated, with fake personal data)
  1. check input               load_prediction / load_notes
  2. mask personal data        Bedrock guardrail ApplyGuardrail INPUT (ANONYMIZE) + local safety net   B3
  3. call the model            Bedrock Converse, Amazon Nova Micro, guardrail attached                 B1
  4. validate the reply        exact JSON contract, one retry                                          B2
  5. block unsafe drafts       ApplyGuardrail OUTPUT + local checks                                    B4
  6. safe fallback             timeout, service error, invalid or unsafe draft -> template             B5
```

| File | Purpose |
|---|---|
| `src/app/tutor_note.py` | The app (command line) |
| `guardrail.yaml`, `scripts/deploy-guardrail.sh` | The Bedrock guardrail as CloudFormation |
| `data/synthetic/tutor_notes/` | Fabricated tutor notes (normal, harsh, prompt injection) |
| `events/prediction-example.json` | A saved endpoint response, so the endpoint does not have to be running |
| `tests/test_app.py` | 41 tests, no AWS or provider calls (also run in CI) |

## Guardrail policy and why

| Policy | Input (tutor notes) | Output (draft) | Why |
|---|---|---|---|
| Names, emails, phones, addresses | **Masked** (`{NAME}`, `{EMAIL}`...) | **Blocked** | The model never needs to know who the student is; a draft must never contain contact details |
| Student ID (7 digits, regex) | **Masked** (`{STUDENT_ID}`) | **Blocked** | Same reason; IDs are not a built-in PII type |
| Hate, insults, sexual, violence, misconduct | Blocked | Blocked | Outreach must be respectful |
| Prompt attack | Blocked | — | Notes must not be able to override the instructions |
| Words: lazy, hopeless, worthless, useless, kicked out; profanity | Blocked | Blocked | Judgemental labels discourage students |

The app adds its own checks on every draft (personal data, harsh wording, sensitive attributes such as
disability or home area, health or diagnosis words, and any mention of scores or AI), and never sends
factors that describe who the student is (home-area deprivation band, region, education) to the model.

## Model provider: Bedrock, with free fallbacks

New AWS accounts can start with every Bedrock model quota at 0 ("Too many tokens per day"), even
though the guardrail itself works. Until AWS raises the quota, the drafting step can use another
provider with `--provider` (or `MODEL_PROVIDER` in `.env`). Nothing else changes: the Bedrock
guardrail still masks personal data before the call and checks the draft after it, and the same
validation, local checks and fallbacks apply to every provider's reply.

| Provider | Setting | Credential (in `.env`, ignored by Git) | Notes |
|---|---|---|---|
| Amazon Bedrock, Nova Micro | `bedrock` (default) | none: IAM | The intended design |
| GitHub Models | `github` | `GITHUB_MODELS_TOKEN`: fine-grained token with only **Models: read** | Free, rate-limited, for every GitHub account (public preview) |
| Groq | `groq` | `GROQ_API_KEY` | Free plan, rate-limited |
| Google Gemini | `gemini` | `GEMINI_API_KEY` | Free tier with `gemini-3.5-flash-lite`; free-tier content may be used to improve Google's products, so only masked, fabricated data is sent |

Only masked text leaves AWS, and all notes in this project are fabricated. A real deployment would
keep student data inside Bedrock, which is the default once the account quota is raised.

## Run it

Load the settings in a new terminal first:

```bash
cd ~/code/student-risk-mlops && source .venv/bin/activate && set -a && source .env && set +a
```

### 1. Deploy the guardrail (once)

```bash
bash scripts/deploy-guardrail.sh
set -a; source .env; set +a
```

Evidence **21-guardrail-config.png**: Bedrock console → **Guardrails** → `student-risk-guardrail`
(content filters, prompt attack, sensitive information, word filters).

### 2. B1 and B3: a successful draft, with personal data masked first

```bash
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --show-masked
```

Evidence **22-fm-success.png** (`"status": "drafted"`, the note, model ID, attempts) and
**23-pii-masked.png** (notes as written, then what the model receives: `{NAME}`, `{STUDENT_ID}`,
`{EMAIL}`, `{PHONE}`; `"pii"` counts by type).

### 3. B2: invalid model output

```bash
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --mock-model invalid-once
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --mock-model invalid
```

`--mock-model` replaces only the model's reply; masking and the guardrail checks are still live.
First run: rejected, retried, accepted (`"attempts": 2`). Second: rejected twice, safe template
(`"reason": "invalid_output"`, exit code 3). Evidence **24-output-validation.png**.

### 4. B4: unsafe output blocked

```bash
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --mock-model unsafe
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/harsh_note.txt
```

First: an insulting draft with contact details is blocked by the guardrail (OUTPUT) and the local
checks (`"reason": "unsafe_output"`, `"problems"` lists each one). Second: harsh notes are blocked on
input, so the model is never called (`"status": "blocked_input"`, exit code 4).
Evidence **25-unsafe-blocked.png**.

### 5. B5: timeout and failure

```bash
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --timeout 0.001
python src/app/tutor_note.py --prediction events/prediction-example.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt --force-failure
```

`--timeout 0.001` gives the AWS SDK one millisecond to read the answer, so the call times out for
real. Both end with the safe template (`"reason": "timeout"` / `"model_error"`), marked for review.
Evidence **26-fm-failure-fallback.png**.

### 6. Tests

```bash
pytest -v tests/test_app.py
```

Evidence **27-app-tests.png**.

### 7. End to end with the live endpoint (video day only)

With the endpoint deployed from GitHub Actions:

```bash
python src/app/tutor_note.py --endpoint student-risk --features events/student.json \
  --notes data/synthetic/tutor_notes/missed_assessment.txt
```

## Clean-up

```bash
aws cloudformation delete-stack --stack-name student-risk-guardrail
```
