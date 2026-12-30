# Shared helpers for engine install recipes. Sourced by scripts/engines/<env>.sh.
#
# The same recipes run at image build time (ENVS_DIR=/opt/envs, SRC_DIR=/opt/src) and at
# runtime from the /ui engine manager (ENVS_DIR=/data/envs, SRC_DIR=/data/src), so an
# engine installed either way is identical. An env counts as installed only once
# `$ENV/.chorus-installed` exists (written by finish_env).
set -euo pipefail

: "${ENVS_DIR:=/opt/envs}"
: "${SRC_DIR:=/opt/src}"
: "${TORCH_INDEX:=https://download.pytorch.org/whl/cu128}"
: "${TORCH_VERSION:=2.8.0}"
# uv override: triton (~156 MB) is only used by torch.compile, which these engines do not call.
NO_TRITON='triton ; sys_platform == "never"'
export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

log() { echo "[$(date +%H:%M:%S)] $*"; }

# begin_env <env-name> <python-version>: (re)create an empty venv at $ENV
begin_env() {
  ENV="$ENVS_DIR/$1"
  ENV_NAME="$1"
  log "creating venv $ENV (python $2)"
  rm -rf "$ENV"
  mkdir -p "$ENVS_DIR"
  uv venv --relocatable --python "$2" "$ENV"
  export VIRTUAL_ENV="$ENV"
  # uv venvs have no setuptools; several engines (resemble-perth, openai-whisper) import
  # pkg_resources at runtime, which setuptools 81 removed.
  uv pip install -q "setuptools<81"
}

# clone_repo <dir-name> <url> <commit>: shallow checkout of one commit (+ submodules) into $SRC
clone_repo() {
  SRC="$SRC_DIR/$1"
  log "fetching $2 @ $3 into $SRC"
  rm -rf "$SRC"
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  git -C "$SRC" remote add origin "$2"
  git -C "$SRC" fetch -q --depth 1 origin "$3"
  git -C "$SRC" -c advice.detachedHead=false checkout -q FETCH_HEAD
  git -C "$SRC" submodule update -q --init --recursive --depth 1
}

# finish_env <version-string>: mark the env as complete
finish_env() {
  # hf_xet: chunk-parallel Hugging Face downloads. Standalone wheel, no deps; an older
  # huggingface_hub pinned by the engine simply ignores it.
  uv pip install -q --python "$ENV/bin/python" hf_xet || log "hf_xet not installed (optional)"
  # cuDNN 8 (torch <=2.3 wheels) dlopens an unversioned libnvrtc.so, but the nvidia-cuda-nvrtc
  # wheel ships only libnvrtc.so.<ver>; without the link, conv layers crash the worker at runtime.
  for d in "$ENV"/lib/python3*/site-packages/nvidia/cuda_nvrtc/lib; do
    if [ -d "$d" ] && [ ! -e "$d/libnvrtc.so" ]; then
      v=$(ls "$d" | grep -E '^libnvrtc\.so\.[0-9.]+$' | head -1)
      [ -n "$v" ] && ln -s "$v" "$d/libnvrtc.so" && log "linked $d/libnvrtc.so -> $v"
    fi
  done
  printf '{"engine": "%s", "version": "%s", "installed_at": "%s"}\n' \
    "$ENV_NAME" "$1" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$ENV/.chorus-installed"
  log "installed $ENV_NAME ($1): $(du -sh "$ENV" | cut -f1)"
}
