#!/usr/bin/env bash
# One-time (and re-runnable) install on a vast.ai RTX 5090 instance:
# system packages, Caddy, cloudflared, Deno, Node, the CUDA 12.8 Python stack,
# the annotation frontend and the pinned model snapshots.
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"

[[ $EUID -eq 0 ]] || die "run as root (vast.ai containers log in as root)"
mkdir -p "$BIN_DIR" "$LOG_DIR" "$HF_HOME"
load_env

log "checking GPU driver"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found; rent an instance with a GPU"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
cuda_max="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9.]*\).*/\1/p' | head -1)"
if [[ -n "$cuda_max" ]] && [[ "$(printf '%s\n12.8\n' "$cuda_max" | sort -V | head -1)" != "12.8" ]]; then
    die "driver supports CUDA $cuda_max; the RTX 5090 stack needs 12.8+ (filter vast.ai offers by Max CUDA >= 12.8)"
fi

log "installing system packages"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    git curl ca-certificates unzip xz-utils build-essential pkg-config \
    python3 python3-venv python3-dev ffmpeg supervisor tmux >/dev/null
python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version' ||
    die "Python 3.11+ required; use an Ubuntu 24.04 image"

fetch() { # url destination
    curl -fsSL --retry 3 -o "$2.part" "$1" && mv "$2.part" "$2"
}

if [[ ! -x "$BIN_DIR/caddy" ]]; then
    log "installing Caddy"
    fetch "https://caddyserver.com/api/download?os=linux&arch=amd64" "$BIN_DIR/caddy"
    chmod +x "$BIN_DIR/caddy"
fi
if [[ ! -x "$BIN_DIR/cloudflared" ]]; then
    log "installing cloudflared"
    fetch https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 \
        "$BIN_DIR/cloudflared"
    chmod +x "$BIN_DIR/cloudflared"
fi
if [[ ! -x "$BIN_DIR/deno" ]]; then
    # yt-dlp uses a JavaScript runtime for YouTube's player challenges.
    log "installing Deno"
    fetch https://github.com/denoland/deno/releases/latest/download/deno-x86_64-unknown-linux-gnu.zip \
        "$BIN_DIR/deno.zip"
    unzip -o -q "$BIN_DIR/deno.zip" -d "$BIN_DIR" && rm "$BIN_DIR/deno.zip"
fi
if [[ ! -x "$BIN_DIR/node/bin/node" ]]; then
    log "installing Node 22 (frontend build)"
    name="$(curl -fsSL https://nodejs.org/dist/latest-v22.x/SHASUMS256.txt |
        awk '/linux-x64\.tar\.xz$/ {print $2; exit}')"
    [[ -n "$name" ]] || die "could not find the Node 22 tarball"
    fetch "https://nodejs.org/dist/latest-v22.x/$name" "$BIN_DIR/node.tar.xz"
    rm -rf "$BIN_DIR/node" && mkdir -p "$BIN_DIR/node"
    tar -xJf "$BIN_DIR/node.tar.xz" -C "$BIN_DIR/node" --strip-components=1
    rm "$BIN_DIR/node.tar.xz"
fi
caddy version
cloudflared --version
deno --version | head -1
node --version

log "creating Python environment in $VENV"
[[ -d "$VENV" ]] || python3 -m venv "$VENV"
python -m pip install -q --upgrade pip wheel
# Install the Blackwell (sm_120) CUDA 12.8 wheels first, then pin them so the
# project extras cannot replace them with a different build.
python -m pip install -q --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
python -m pip freeze | grep -E '^(torch|torchvision|torchaudio)==' >"$VENV/torch-constraints.txt"
python -m pip install -q -c "$VENV/torch-constraints.txt" \
    -r "$DEPLOY_DIR/requirements-cuda128.txt" \
    -e "$REPO_DIR[teacher,gpu,head,web,youtube,scoring]"
python -m pip check || log "WARNING: pip check reported conflicts (see above)"
python - <<'PY'
import torch
assert torch.cuda.is_available(), "CUDA is not available to PyTorch"
print("torch", torch.__version__, "cuda", torch.version.cuda,
      "device", torch.cuda.get_device_name(0), "capability", torch.cuda.get_device_capability(0))
PY
qwen-diar doctor --gpu --gpu-dtype bfloat16

log "building annotation frontend"
npm --prefix "$REPO_DIR/annotation-web" ci --no-audit --no-fund --loglevel=error
npm --prefix "$REPO_DIR/annotation-web" run build

log "downloading pinned models"
cd "$REPO_DIR"
python "$DEPLOY_DIR/download_models.py" --data-root "$REPO_DIR/data"

mkdir -p "$REPO_DIR/data/private" "$REPO_DIR/runs"
chmod 700 "$REPO_DIR/data/private"
python -m pip freeze --exclude-editable >"$REPO_DIR/runs/packages-vastai.txt"
git -C "$REPO_DIR" rev-parse HEAD >"$REPO_DIR/runs/revision-vastai.txt"
nvidia-smi -q >"$REPO_DIR/runs/gpu-info-vastai.txt"
date -Is >"$SETUP_MARKER"
log "setup complete; start services with: bash $DEPLOY_DIR/start.sh"
