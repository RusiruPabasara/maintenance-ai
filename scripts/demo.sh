#!/usr/bin/env bash
# Run the application. Usage: bash scripts/demo.sh [options for app/workorder.py]
set -euo pipefail
cd "$(dirname "$0")/.."
export AWS_REGION=us-east-1
get() { aws cloudformation describe-stacks --region "$AWS_REGION" --stack-name "${STACK_NAME:-maintenance-ai}" \
  --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text; }
GUARDRAIL_ID=$(get GuardrailId); GUARDRAIL_VERSION=$(get GuardrailVersion)
export GUARDRAIL_ID GUARDRAIL_VERSION
python3 app/workorder.py "$@"
