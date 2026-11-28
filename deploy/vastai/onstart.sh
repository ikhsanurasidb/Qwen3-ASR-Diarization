#!/usr/bin/env bash
# vast.ai "On-start script" entry point: first boot installs everything, later
# boots only start the services. Progress: tail -f /workspace/logs/onstart.log
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
mkdir -p "$LOG_DIR"
exec >>"$LOG_DIR/onstart.log" 2>&1
log "on-start (repo $(git -C "$REPO_DIR" rev-parse --short HEAD))"
if [[ ! -f "$SETUP_MARKER" ]]; then
    log "first boot: running setup (takes roughly 20-40 minutes)"
    bash "$DEPLOY_DIR/setup.sh" 2>&1 | tee -a "$LOG_DIR/setup.log"
fi
bash "$DEPLOY_DIR/start.sh"
