#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
load_env
cd "$REPO_DIR" # the app resolves data/, runs/ and annotation-web/dist from here
exec python -m qwen3_asr_diarization.youtube_ingest_web --data-root data --port "$APP_PORT"
