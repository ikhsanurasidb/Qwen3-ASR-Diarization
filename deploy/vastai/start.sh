#!/usr/bin/env bash
# Start (or restart) the dashboard, Caddy and the Cloudflare tunnel.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
[[ -f "$SETUP_MARKER" ]] || die "run setup first: bash $DEPLOY_DIR/setup.sh"
load_env
mkdir -p "$LOG_DIR"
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
