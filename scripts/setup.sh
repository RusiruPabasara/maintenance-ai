#!/usr/bin/env bash
# Create the AWS resources. Usage: bash scripts/setup.sh <github-owner> <github-repo>
set -euo pipefail
cd "$(dirname "$0")/.."
OWNER=${1:?Give your GitHub user name}; REPO=${2:?Give your repository name}
export AWS_REGION=us-east-1 AWS_DEFAULT_REGION=us-east-1
STACK=${STACK_NAME:-maintenance-ai}
python3 -m pip install --user --quiet --upgrade boto3

# An AWS account can hold only one GitHub sign-in provider. Reuse one that is
# already there, unless this stack made it.
CREATE=true
if aws iam list-open-id-connect-providers --output text | grep -q token.actions.githubusercontent.com \
  && ! aws cloudformation describe-stack-resource --stack-name "$STACK" --logical-resource-id GitHubProvider >/dev/null 2>&1
then CREATE=false; fi

aws cloudformation deploy --stack-name "$STACK" --template-file infra/template.yaml \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset \
  --parameter-overrides GitHubOwner="$OWNER" GitHubRepo="$REPO" CreateGitHubProvider="$CREATE"
aws cloudformation describe-stacks --stack-name "$STACK" --output table \
  --query "Stacks[0].Outputs[].[OutputKey,OutputValue]"
