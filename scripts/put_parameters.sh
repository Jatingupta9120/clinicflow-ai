#!/usr/bin/env bash
# Store secrets in Parameter Store. Usage: DATABASE_URL=postgresql://... scripts/put_parameters.sh
set -euo pipefail
: "${DATABASE_URL:?set DATABASE_URL to your cloud Postgres (with sslmode=require)}"
put() { aws ssm put-parameter --name "$1" --type SecureString --value "$2" --overwrite >/dev/null && echo "saved $1"; }
put /clinicflow/database-url "$DATABASE_URL"
put /clinicflow/app-secret "$(openssl rand -hex 32)"
api_key=$(openssl rand -hex 12)
put /clinicflow/api-key "$api_key"
echo "Demo API key (enter it in the web UI): $api_key"
