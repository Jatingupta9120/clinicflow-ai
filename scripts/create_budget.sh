#!/usr/bin/env bash
# Do this before anything else. Usage: scripts/create_budget.sh you@example.com [limit-usd]
set -euo pipefail
email=${1:?usage: create_budget.sh EMAIL [LIMIT_USD]}
limit=${2:-10}
account=$(aws sts get-caller-identity --query Account --output text)
notify() {
  printf '{"Notification":{"NotificationType":"%s","ComparisonOperator":"GREATER_THAN","Threshold":%s},"Subscribers":[{"SubscriptionType":"EMAIL","Address":"%s"}]}' "$1" "$2" "$email"
}
aws budgets create-budget --account-id "$account" \
  --budget "{\"BudgetName\":\"clinicflow-monthly\",\"BudgetLimit\":{\"Amount\":\"$limit\",\"Unit\":\"USD\"},\"TimeUnit\":\"MONTHLY\",\"BudgetType\":\"COST\"}" \
  --notifications-with-subscribers "[$(notify ACTUAL 50),$(notify ACTUAL 100),$(notify FORECASTED 100)]"
echo "Budget of \$$limit/month created; alerts go to $email. A budget warns, it does not stop spending."
