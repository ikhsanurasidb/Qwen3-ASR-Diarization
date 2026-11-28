#!/usr/bin/env bash
# Start (or restart) the dashboard, Caddy and the Cloudflare tunnel.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ -f "$SETUP_MARKER" ]] || die "run setup first: bash $DEPLOY_DIR/setup.sh"
load_env
mkdir -p "$LOG_DIR"
# The tracked inventory (inventory/inventory.csv) seeds data/inventory.csv, which the
# dashboard reads. Never overwrite an existing copy: it may hold reviewer edits.
if [[ ! -f "$REPO_DIR/data/inventory.csv" ]]; then
    mkdir -p "$REPO_DIR/data"
    cp "$REPO_DIR/inventory/inventory.csv" "$REPO_DIR/data/inventory.csv"
    log "installed inventory/inventory.csv as data/inventory.csv"
elif ! cmp -s "$REPO_DIR/inventory/inventory.csv" "$REPO_DIR/data/inventory.csv"; then
    log "NOTE: data/inventory.csv differs from inventory/inventory.csv (kept as is; copy it over to apply the tracked version)"
fi
export QD_DEPLOY="$DEPLOY_DIR" QD_LOGS="$LOG_DIR"
ctl() { supervisorctl -c "$DEPLOY_DIR/supervisord.conf" "$@"; }
pidfile=/tmp/qwen-diar-supervisord.pid
if [[ -f "$pidfile" ]] && kill -0 "$(cat "$pidfile")" 2>/dev/null; then
    log "restarting services"
    ctl restart all
else
    rm -f /tmp/qwen-diar-supervisor.sock
    log "starting services"
    supervisord -c "$DEPLOY_DIR/supervisord.conf"
fi
for _ in $(seq 1 60); do
    if curl -fs -o /dev/null "http://127.0.0.1:$APP_PORT/"; then
        log "dashboard is up; public URL is the hostname configured on your tunnel"
        ctl status
        exit 0
    fi
    sleep 2
done
ctl status || true
die "dashboard did not answer within 120 s; see $LOG_DIR/app.log"
