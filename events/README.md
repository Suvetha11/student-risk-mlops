# Test requests (fabricated)

Made-up students for testing the endpoint. They describe no real person.

| File | Used by | Expected result |
|---|---|---|
| `student.json` | `scripts/smoke-containers.sh`, `scripts/deploy-approved.sh` | HTTP 200 with `risk_probability`, `at_risk`, `top_factors` and `modelVersion` |
| `student-invalid.json` | `scripts/smoke-containers.sh` | HTTP 400: `early_avg_score` is 148, above the 0–100 range |
