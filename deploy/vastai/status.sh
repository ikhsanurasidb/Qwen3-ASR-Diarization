#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export QD_DEPLOY="$DEPLOY_DIR" QD_LOGS="$LOG_DIR"
supervisorctl -c "$DEPLOY_DIR/supervisord.conf" status || true
printf 'dashboard (local): '
curl -fs -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:$APP_PORT/" || echo down
printf 'proxy without login (expect 401): '
curl -s -o /dev/null -w '%{http_code}\n' "http://127.0.0.1:$PROXY_PORT/" || echo down
nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total --format=csv,noheader
df -h "$WORKSPACE" | tail -1
echo "logs: $LOG_DIR (app.log, caddy.log, tunnel.log, setup.log)"
