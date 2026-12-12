#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
sudo -n docker compose --env-file .env -p trading_bot_micro -f docker-compose.micro.yml \
  exec -T micro python -B - < micro_scalping/benchmark.py |
  sudo -n docker compose --env-file .env -f docker-compose.yml exec -T web python manage.py benchmark_micro
