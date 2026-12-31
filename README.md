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

## Run it locally (no AWS account needed)

Use Python 3.10.

```bash
pip install -r requirements-dev.txt
python -m pytest -v
python scripts/local_gate_demo.py    # the gate accepts a good model and rejects a bad one
```

## Run it on AWS

Run these in AWS CloudShell, in us-east-1, from the repository folder.

1. Create the resources: `bash scripts/setup.sh <github-user> <repository>`
2. In GitHub, open Settings > Secrets and variables > Actions > Variables. Add
   `AWS_ROLE_ARN` with the `GitHubRoleArn` value that setup printed.
   `JOB_INSTANCE` is optional and defaults to `ml.t3.medium`.
3. In GitHub Actions, run **2 Train and register**.
4. Read the metrics and approve: `python3 scripts/approve.py --version 1`
5. In GitHub Actions, run **3 Deploy approved model**.
6. Check authentication: `python3 scripts/check_auth.py`
7. Run the application: `bash scripts/demo.sh`
8. Show an outage: `bash scripts/demo.sh --simulate-outage`
9. Show a prompt attack: `bash scripts/demo.sh --case data/cases/prompt_attack.json`
10. Delete everything: `python3 scripts/cleanup.py`

GitHub signs in to AWS with short-lived tokens, so the repository holds no AWS keys.

## Evidence

Put screenshots in `docs/evidence/` and link each one here.

| Criterion | Evidence |
| --- | --- |
| Automated cloud pipeline | TODO |
| Gate and failure test | TODO |
| Registry, versions and approval | TODO |
| Separate deployment workflow | TODO |
| Authenticated inference | TODO |
| Foundation model success | TODO |
| Output validation, guardrail and outage | TODO |
| Demonstration video | TODO |

## Reused code and contributions

- The scikit-learn container is supplied by AWS.
- An AI assistant (Claude) wrote the code, the synthetic data generator and the first draft of
  the documents.
- My own contributions: TODO (for example: chose the use case, reviewed the code, set up AWS and
  GitHub, ran the pipeline, approved the model, collected the evidence, recorded the demo)
