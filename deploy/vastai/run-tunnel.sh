#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_env
# cloudflared reads the token from TUNNEL_TOKEN, keeping it out of the process list.
export TUNNEL_TOKEN="$CF_TUNNEL_TOKEN"
unset CF_TUNNEL_TOKEN WEB_PASSWORD HF_TOKEN
exec cloudflared tunnel --no-autoupdate run
