# Sewing machine breakdown prediction and safe work orders

A prototype for mechanics in a garment factory. A custom ML model predicts whether a
sewing machine is at high risk of breaking down. A managed foundation model then turns the prediction
and the mechanic's notes into a short work order.

All machine readings, names, phone numbers and IDs in this repository are made up.

## Architecture

![Architecture](docs/architecture.png)


## What is where

| Path | Purpose |
| --- | --- |
| `ml/` | Data generation, training, evaluation gate and endpoint code |
| `scripts/run_pipeline.py` | Defines and starts the SageMaker pipeline |
| `scripts/approve.py`, `scripts/deploy.py` | Approval, deployment and rollback |
| `scripts/check_auth.py` | Compares a call without credentials to a signed call |
| `app/` | Personal data protection, foundation model call, validation and fallback |
| `infra/template.yaml` | Bucket, roles, model registry and guardrail |
| `.github/workflows/` | 1 Tests, 2 Train and register, 3 Deploy approved model |
| `data/` | Synthetic training data, test data and application cases |
| `docs/` | Decision note and evidence |

## Evidence

Put screenshots in `docs/evidence/` and link each one here.

| Criterion | Evidence |
| --- | --- |
| Automated cloud pipeline | [Training](docs/evidence/train.png), [pipeline runs](docs/evidence/pipeline.png) |
| Gate and failure test | [Rejected model](docs/evidence/rejected.png), [tests](docs/evidence/tests.png) |
| Registry, versions and approval | [Registry](docs/evidence/registry.png), [approval](docs/evidence/approval.png) |
| Separate deployment workflow | [Deployment](docs/evidence/deploy.png) |
| Authenticated inference | [Sign-in check](docs/evidence/auth.png) |
| Foundation model success | [Work order](docs/evidence/ai-success.png) |
| Output validation, guardrail and outage | [Outage](docs/evidence/outage.png), [prompt attack](docs/evidence/prompt-attack.png), [validation tests](tests/test_app.py) |
