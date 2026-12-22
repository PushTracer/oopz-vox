#!/usr/bin/env bash
set -euo pipefail

# Local CosyVoice 2-0.5B GPU setup script tailored for 3x GTX 1080 Ti (Pascal SM 6.1, CUDA 12.1).
#
# Why a separate Python 3.10 conda env (`cosyvoice`):
# - FunAudioLLM/CosyVoice relies on `pynini==2.1.5` & `WeTextProcessing`, which frequently fail
#   C++ compilation on Python 3.12 (`pytorch-cu121`). Keeping a dedicated Python 3.10 env leaves
#   your existing `pytorch-cu121` environment completely untouched.
# - Everything (code, conda env, weights, voice prompts) stays under `/home` (plenty of disk)
#   and completely outside the `oopz-mus` Docker image / `/var`.

BOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
COSYVOICE_DIR="${COSYVOICE_DIR:-$HOME/learn_pytorch/CosyVoice}"
MODEL_DIR="${MODEL_DIR:-$BOT_DIR/data/models/CosyVoice2-0.5B}"
VOICES_DIR="${VOICES_DIR:-$BOT_DIR/data/voices}"
CONDA_ENV_NAME="${CONDA_ENV_NAME:-cosyvoice}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://mirror.nju.edu.cn/pytorch/whl/cu121}"
CONDA_FORGE_MIRROR="${CONDA_FORGE_MIRROR:-https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge}"
COSYVOICE_GIT_URL="${COSYVOICE_GIT_URL:-https://github.com/FunAudioLLM/CosyVoice.git}"

echo "==> [1/6] Locating Conda..."
if ! command -v conda >/dev/null 2>&1; then
  for candidate in "$HOME/miniconda3/etc/profile.d/conda.sh" "$HOME/anaconda3/etc/profile.d/conda.sh"; do
    if [ -f "$candidate" ]; then
      # shellcheck disable=SC1090
      source "$candidate"
      break
    fi
  done
else
  eval "$(conda shell.bash hook)"
fi

if ! command -v conda >/dev/null 2>&1; then
  echo "[ERROR] conda not found in PATH or ~/miniconda3."
  exit 1
fi

echo "==> [2/6] Creating Python 3.10 env '$CONDA_ENV_NAME' (keeping existing envs intact)..."
if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV_NAME"; then
  conda create -n "$CONDA_ENV_NAME" -y python=3.10
fi
conda activate "$CONDA_ENV_NAME"

echo "==> [3/6] Installing PyTorch 2.5.1+cu121 (SM 6.1 safe)..."
if python -c "import torch; assert torch.__version__.startswith('2.5.1')" >/dev/null 2>&1; then
  echo "PyTorch 2.5.1 already installed, skipping."
else
  pip install --default-timeout=120 --retries=5 \
    torch==2.5.1 torchaudio==2.5.1 --index-url "$TORCH_INDEX_URL"
fi

echo "==> [4/6] Cloning FunAudioLLM/CosyVoice into $COSYVOICE_DIR..."
mkdir -p "$(dirname "$COSYVOICE_DIR")"
if [ ! -d "$COSYVOICE_DIR/.git" ]; then
  git clone --recursive "$COSYVOICE_GIT_URL" "$COSYVOICE_DIR"
else
  git -C "$COSYVOICE_DIR" submodule update --init --recursive
fi

pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" "setuptools<81" wheel
pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" tiktoken==0.8.0 more-itertools
pip install --default-timeout=120 --retries=5 --no-deps -i "$PIP_INDEX_URL" openai-whisper==20250625 \
  || pip install --default-timeout=120 --retries=5 --no-deps -i "$PIP_INDEX_URL" openai-whisper==20240930

TMP_REQ="$(mktemp)"
trap 'rm -f "$TMP_REQ"' EXIT
grep -viE '^(tensorrt|nvidia-tensorrt|deepspeed|torch|torchaudio|pynini|WeTextProcessing|onnxruntime-gpu|gradio|grpcio|grpcio-tools|fastapi|uvicorn|tensorboard|openai-whisper|tiktoken|pyarrow)([[:space:]=<>!~;]|$)|^(--extra-index-url|--index-url|-i)([[:space:]]|=|$)' \
  "$COSYVOICE_DIR/requirements.txt" > "$TMP_REQ"

pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" -r "$TMP_REQ"
pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" \
  HyperPyYAML==1.2.3 conformer==0.3.2 diffusers==0.29.0 transformers==4.51.3 \
  x-transformers inflect==7.3.1 hydra-core omegaconf lightning \
  librosa soundfile scipy einops matplotlib rich \
  gdown wget protobuf rootutils unidecode pyarrow==18.1.0 \
  onnxruntime-gpu==1.19.2 modelscope
pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" pyworld-prebuilt \
  || pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" cython pyworld

if grep -q "from wetext import" "$COSYVOICE_DIR/cosyvoice/cli/frontend.py" 2>/dev/null; then
  echo "Detected upstream 'wetext' normalizer (skipping slow conda-forge pynini)..."
  pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" wetext
else
  echo "Installing legacy WeTextProcessing + pynini via mirror '$CONDA_FORGE_MIRROR'..."
  conda install -y --override-channels -c "$CONDA_FORGE_MIRROR" pynini
  pip install --default-timeout=120 --retries=5 -i "$PIP_INDEX_URL" WeTextProcessing
fi

COSYVOICE_CHECK_DIR="$COSYVOICE_DIR" python -c "import os, sys; d=os.environ['COSYVOICE_CHECK_DIR']; sys.path[:0]=[d, d + '/third_party/Matcha-TTS']; import hyperpyyaml, conformer, diffusers, transformers, whisper, onnxruntime, gdown, pyarrow, cosyvoice.flow.flow_matching, cosyvoice.dataset.processor; from cosyvoice.cli.cosyvoice import CosyVoice2; print('CosyVoice2 import OK')"

echo "==> [5/6] Downloading iic/CosyVoice2-0.5B from ModelScope into $MODEL_DIR..."
mkdir -p "$(dirname "$MODEL_DIR")"
if [ ! -d "$MODEL_DIR" ] || [ -z "$(ls -A "$MODEL_DIR" 2>/dev/null || true)" ]; then
  python -c "from modelscope import snapshot_download; snapshot_download('iic/CosyVoice2-0.5B', local_dir=r'''$MODEL_DIR''')"
else
  echo "Model directory already exists, skipping download: $MODEL_DIR"
fi

echo "==> [6/6] Initializing voice prompt directory $VOICES_DIR..."
mkdir -p "$VOICES_DIR"
if [ ! -f "$VOICES_DIR/voices.json.example" ]; then
  cat > "$VOICES_DIR/voices.json.example" <<'EOF'
{
  "voices": {
    "default": {
      "label": "默认毒舌版",
      "ref_audio": "default.wav",
      "ref_text": "把这里改成你参考音频里实际说的话，可留空，但填准确后克隆还原度最高。",
      "instruct": "用不耐烦、阴阳怪气、带点挑衅嘲讽的口语语气说",
      "speed": 1.05
    },
    "calm": {
      "label": "平静自然版",
      "ref_audio": "default.wav",
      "instruct": "",
      "speed": 1.0
    }
  }
}
EOF
fi

echo ""
echo "Setup complete! Next steps:"
echo "  1. Drop a clean 3-10s dry voice sample into:"
echo "       $VOICES_DIR/default.wav"
echo "     (optional transcript file: $VOICES_DIR/default.txt)"
echo "     Optionally copy $VOICES_DIR/voices.json.example -> $VOICES_DIR/voices.json"
echo ""
echo "  2. Start the FP32 CosyVoice2 server pinned to GPU 0:"
echo "       conda activate $CONDA_ENV_NAME"
echo "       CUDA_VISIBLE_DEVICES=0 python $BOT_DIR/scripts/local_cosyvoice_server.py \\"
echo "         --gpu 0 --cosyvoice-dir \"$COSYVOICE_DIR\" --model-dir \"$MODEL_DIR\" --voices-dir \"$VOICES_DIR\""
echo ""
echo "  3. Verify host health & oopz-mus Docker container connectivity:"
echo "       curl -fsS http://127.0.0.1:9880/health"
echo "       docker exec oopz-mus python3 -c \"import urllib.request; print(urllib.request.urlopen('http://172.17.0.1:9880/health').read().decode())\""
echo "     (If ufw blocks 172.17.0.1 -> 9880, run: sudo ufw allow in on docker0 to any port 9880)"
