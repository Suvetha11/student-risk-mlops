# Third-party code

## SageMaker AI signal-to-action workshop

- Source: https://github.com/rav94/sagemaker-ai-signal-to-action-workshop
- Licence: MIT, Copyright (c) 2026 Ravindu Fernando. The full licence text is below.
- Used for: the deployment structure of Part A (Docker images, CloudFormation stacks, the launcher,
  approval-gated GitHub deployment and the rollback drill).

Every adapted file says so in its header and lists what was changed for this project.

| File in this repository | Workshop file | Main changes |
|---|---|---|
| `Dockerfile` | `Dockerfile` | Python 3.14, LightGBM's OpenMP library, student-risk scripts |
| `src/ml/serve.py` | `src/serve.py` | Prediction logic from `src/ml/inference.py` (student features, top factors) |
| `scripts/deploy.sh` | `scripts/deploy.sh` | Stack name, OULAD upload, criteria from `config/release_criteria.yaml`, `MODEL_TYPE` |
| `scripts/pipeline-definition.py` | `scripts/pipeline-definition.py` | New PrepareData step, three-metric gate, `ModelType` parameter, training as a Processing job when there is no training quota |
| `scripts/deploy-approved.sh` | `scripts/deploy-approved.sh` | Student request, new unsigned-request check |
| `scripts/setup-github-iam.sh` | `scripts/setup-github-iam.sh` | Stack name and messages |
| `scripts/smoke-containers.sh` | `scripts/smoke-containers.sh` | Fabricated OULAD data, prepare step, student checks |
| `bootstrap.yaml`, `pipeline.yaml` | same names | `raw-data/` and `processed-data/` access, names |
| `registry.yaml`, `studio.yaml`, `template.yaml`, `github-deploy-iam.yaml` | same names | Names and descriptions |
| `.github/workflows/deploy-approved.yml`, the `container-contract` job in `ci.yml` | same names | Names |

## AI signal insight action workshop (Bedrock)

- Source: https://github.com/rav94/ai-signal-insight-action-workshop
- Licence: MIT, Copyright (c) 2026 Emojot Inc. The full licence text is at the end of this file.
- Used for: the pattern of Part B: Converse with a guardrail, a strict JSON contract with one retry,
  and test switches for mock, invalid and failing model output.

| File in this repository | Workshop file | Main changes |
|---|---|---|
| `src/app/tutor_note.py` | `src/analyze/app.py` | Tutor-note use case; personal data masked before the model (ApplyGuardrail INPUT, ANONYMIZE) instead of blocked; second safety check on the draft; real timeouts; safe template fallback; runs as a command-line app, not Lambda |
| `guardrail.yaml` | the guardrail in `template.yaml` | Input ANONYMIZE / output BLOCK for personal data, student-ID regex, prompt-attack filter, word filter |

The machine-learning code (`src/ml/prepare.py`, `train.py`, `evaluate.py`, `gate.py`, `inference.py`)
comes from the author's own earlier work on this use case (see "Prior work" in the README).

### MIT License

```
MIT License

Copyright (c) 2026 Ravindu Fernando

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### MIT License (AI signal insight action workshop)

```
MIT License

Copyright (c) 2026 Emojot Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Architecture diagram icons: AWS Architecture Icons, taken from the SageMaker workshop file docs/architecture/aws/serving-aws.drawio (MIT licence, Copyright (c) 2026 Ravindu Fernando).
