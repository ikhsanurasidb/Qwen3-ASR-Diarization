#!/usr/bin/env bash
# Stop all services. Running GPU jobs end after their current step and are marked
# interrupted; training keeps its last saved checkpoint for resume.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
export QD_DEPLOY="$DEPLOY_DIR" QD_LOGS="$LOG_DIR"
supervisorctl -c "$DEPLOY_DIR/supervisord.conf" shutdown || log "services were not running"
