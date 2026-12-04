#!/usr/bin/env bash
# scripts/scale.sh 1  before a demo, scripts/scale.sh 0  afterwards.
set -euo pipefail
count=${1:?usage: scale.sh COUNT}
aws ecs update-service --cluster clinicflow --service clinicflow-backend --desired-count "$count" >/dev/null
aws ecs wait services-stable --cluster clinicflow --services clinicflow-backend
echo "clinicflow-backend is running $count task(s)"
