#!/usr/bin/env bash
set -euo pipefail

# One-command setup script for Linux servers (with China mirror defaults)

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
PLAYWRIGHT_DOWNLOAD_HOST="${PLAYWRIGHT_DOWNLOAD_HOST:-https://npmmirror.com/mirrors/playwright}"
export PIP_INDEX_URL
export PLAYWRIGHT_DOWNLOAD_HOST

echo "==> [1/6] Checking Python 3.10+..."
PYTHON_BIN="${PYTHON_BIN:-python3}"
"$PYTHON_BIN" -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ required"'

echo "==> [2/6] Checking system ffmpeg..."
if ! command -v ffmpeg >/dev/null 2>&1; then
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update && sudo apt-get install -y ffmpeg
  else
    echo "[WARN] ffmpeg not found and apt-get unavailable; please install ffmpeg manually."
  fi
else
  echo "ffmpeg already installed: $(command -v ffmpeg)"
fi

echo "==> [3/6] Creating virtual environment (.venv)..."
if [ ! -d ".venv" ]; then
  "$PYTHON_BIN" -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "==> [4/6] Installing oopz-mus and local ASR dependencies (mirror: $PIP_INDEX_URL)..."
pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" -e ".[asr]"

echo "==> [5/6] Installing Playwright Chromium (mirror: $PLAYWRIGHT_DOWNLOAD_HOST)..."
python -m playwright install chromium
if command -v apt-get >/dev/null 2>&1; then
  sudo .venv/bin/python -m playwright install-deps chromium || {
    echo "[WARN] playwright install-deps failed (common on older distros like Ubuntu 18.04)."
    echo "       If Chromium fails to launch due to GLIBC version, please use Docker Compose instead:"
    echo "       docker compose up -d --build"
  }
fi

echo "==> [6/6] Downloading local SenseVoice + Silero VAD models..."
python scripts/download_asr_model.py

if [ ! -f ".env" ]; then
  cp .env.example .env
  echo "Created .env from .env.example (please fill in your Oopz alt account credentials)"
fi

if [ ! -f "config.yaml" ]; then
  cp config.example.yaml config.yaml
  echo "Created config.yaml from config.example.yaml"
fi

echo ""
echo "Setup complete! Next steps:"
echo "  1. Edit .env with your Oopz bot account credentials"
echo "  2. Optionally edit config.yaml (wake words, default channels, volume)"
echo "  3. Start bot: source .venv/bin/activate && oopz-mus"
