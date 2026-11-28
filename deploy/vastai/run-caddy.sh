#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_env
WEB_PASSWORD_HASH="$(caddy hash-password --plaintext "$WEB_PASSWORD")"
unset WEB_PASSWORD CF_TUNNEL_TOKEN HF_TOKEN
export WEB_USER WEB_PASSWORD_HASH
exec caddy run --config "$DEPLOY_DIR/Caddyfile" --adapter caddyfile
