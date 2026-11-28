# Shared paths and helpers for the vast.ai scripts. Source it; do not run it.
# shellcheck shell=bash
set -euo pipefail

DEPLOY_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "$DEPLOY_DIR/../.." && pwd)"
WORKSPACE="${WORKSPACE:-/workspace}"
ENV_FILE="${QD_ENV_FILE:-$WORKSPACE/qwen-diar.env}"
BIN_DIR="$WORKSPACE/bin"
LOG_DIR="$WORKSPACE/logs"
VENV="${QD_VENV:-$REPO_DIR/.venv-gpu}"
SETUP_MARKER="$VENV/.setup-complete"
APP_PORT=8766
PROXY_PORT=18080
export WORKSPACE ENV_FILE BIN_DIR LOG_DIR VENV REPO_DIR DEPLOY_DIR APP_PORT PROXY_PORT
export HF_HOME="${HF_HOME:-$WORKSPACE/hf-cache}"
export PATH="$BIN_DIR:$BIN_DIR/node/bin:$VENV/bin:$PATH"

log() { printf '[%s] %s\n' "$(date '+%F %T')" "$*"; }
die() { log "ERROR: $*" >&2; exit 1; }

# Create the env file once from variables passed to the container (vast.ai template
# "-e KEY=VALUE"); afterwards the file is the single source of truth.
ensure_env_file() {
    mkdir -p "$WORKSPACE"
    if [[ ! -f "$ENV_FILE" ]]; then
        [[ -n "${CF_TUNNEL_TOKEN:-}" && -n "${WEB_PASSWORD:-}" ]] ||
            die "create $ENV_FILE from deploy/vastai/qwen-diar.env.example, or pass CF_TUNNEL_TOKEN and WEB_PASSWORD as container environment variables"
        umask 077
        {
            printf 'CF_TUNNEL_TOKEN=%q\n' "$CF_TUNNEL_TOKEN"
            printf 'WEB_USER=%q\n' "${WEB_USER:-admin}"
            printf 'WEB_PASSWORD=%q\n' "$WEB_PASSWORD"
            printf 'HF_TOKEN=%q\n' "${HF_TOKEN:-}"
        } >"$ENV_FILE"
        log "wrote $ENV_FILE from container environment"
    fi
    chmod 600 "$ENV_FILE"
}

load_env() {
    ensure_env_file
    set -a
    # shellcheck disable=SC1090
    source "$ENV_FILE"
    set +a
    : "${WEB_USER:=admin}"
    [[ -n "${CF_TUNNEL_TOKEN:-}" ]] || die "CF_TUNNEL_TOKEN is empty in $ENV_FILE"
    [[ ${#WEB_PASSWORD} -ge 12 ]] || die "WEB_PASSWORD in $ENV_FILE must be at least 12 characters"
    [[ -n "${HF_TOKEN:-}" ]] || unset HF_TOKEN
}
