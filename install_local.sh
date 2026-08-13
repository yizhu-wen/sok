#!/usr/bin/env bash
#
# No-Docker, no-sudo installer for the audio-watermarking demo.
#
# Use this when you cannot install or run Docker (no root, no docker group,
# shared GPU cluster, ...).  It builds the same three isolated Python
# environments the Docker image uses, directly in your home directory:
#
#   envs/demo     main env  — Gradio UI, metrics, AudioSeal, WavMark,
#                             SilentCipher, audiowmark, FSVC, Patchwork,
#                             Norm-space   (torch 2.0.0, pinned by silentcipher)
#   envs/torch27  Timbre + AWARE workers   (torch 2.7)
#   envs/tf212    RobustDNN worker         (TensorFlow 2.12, CPU)
#
#   ./install_local.sh                 install, then launch the demo
#   ./install_local.sh --cpu           force CPU-only torch wheels (smaller)
#   ./install_local.sh --gpu           force CUDA torch wheels
#   ./install_local.sh --no-launch     install only
#   ./install_local.sh --port 7861     serve on a different port
#   ./install_local.sh --envs-dir DIR  put the environments somewhere else
#
# Requirements (all user-level, no root needed):
#   - python3.10 or python3.11 with the venv module
#   - network access to PyPI and huggingface.co
#   - ~12 GB of free disk for the three environments
#
# Optional extras are auto-detected and skipped cleanly if unavailable:
#   - ffmpeg   : needed by the MP3-compression distortion.  If it is not on
#                PATH, a static build is installed from PyPI (imageio-ffmpeg).
#   - audiowmark: a C++ CLI.  Built from source only if the required -dev
#                libraries are already present; otherwise that one method is
#                shown as unavailable in the UI and everything else works.

set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENVS_DIR="$SCRIPT_DIR/envs"
PORT=7860
LAUNCH=1
ACCEL="auto"          # auto | cpu | gpu

log()  { printf '\033[1;34m[install-local]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[install-local]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[install-local]\033[0m %s\n' "$*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cpu)       ACCEL="cpu"; shift ;;
        --gpu)       ACCEL="gpu"; shift ;;
        --no-launch) LAUNCH=0; shift ;;
        --port)      PORT="${2:?--port needs a value}"; shift 2 ;;
        --envs-dir)  ENVS_DIR="${2:?--envs-dir needs a value}"; shift 2 ;;
        -h|--help)   grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "Unknown option: $1 (see --help)" ;;
    esac
done

# ── 1. Pick a suitable interpreter ───────────────────────────────────────────
# torch 2.0.0 (main env) and TensorFlow 2.12 (RobustDNN) both cap out at
# Python 3.11, so 3.10/3.11 is the workable range for all three environments.
PY=""
for cand in python3.11 python3.10; do
    if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import venv" 2>/dev/null; then
        PY="$cand"; break
    fi
done
if [[ -z "$PY" ]]; then
    warn "No python3.11 / python3.10 with the venv module found."
    warn "Current default: $(command -v python3 >/dev/null && python3 -V 2>&1 || echo none)"
    warn "Options without root:"
    warn "  - module load python/3.11   (HPC clusters often provide modules)"
    warn "  - conda create -n sok python=3.11   (if conda/miniforge is available)"
    warn "  - install a user-local Python with pyenv: https://github.com/pyenv/pyenv"
    die  "Then re-run this script."
fi
log "Using $PY ($("$PY" -V 2>&1))"

# ── 2. CPU or CUDA wheels ────────────────────────────────────────────────────
if [[ "$ACCEL" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        ACCEL="gpu"
    else
        ACCEL="cpu"
    fi
fi
TORCH_MAIN=(torch==2.0.0 torchaudio==2.0.1)
TORCH_27=(torch==2.7.0 torchaudio==2.7.0)
if [[ "$ACCEL" == "gpu" ]]; then
    # Default PyPI torch wheels bundle their own CUDA runtime — no system CUDA
    # install and no root required.  They are large (~2 GB per environment).
    TORCH_INDEX=()
    log "GPU detected — installing CUDA torch wheels (large download)."
    log "RobustDNN stays on CPU: TensorFlow 2.12 needs system CUDA libraries."
else
    TORCH_INDEX=(--index-url https://download.pytorch.org/whl/cpu)
    log "Installing CPU-only torch wheels."
fi

mkdir -p "$ENVS_DIR" || die "Cannot create $ENVS_DIR"

make_env() {   # make_env <name> <requirements-file> [extra pip args...]
    local name="$1" req="$2"; shift 2
    local env_dir="$ENVS_DIR/$name"
    if [[ -x "$env_dir/bin/python" ]]; then
        log "env '$name' already exists — skipping (delete $env_dir to rebuild)"
        return 0
    fi
    log "Creating env '$name' ..."
    "$PY" -m venv "$env_dir" || return 1
    "$env_dir/bin/pip" install -q --upgrade pip setuptools wheel || return 1
    if [[ $# -gt 0 ]]; then
        log "  installing torch for '$name' (this is the slow part) ..."
        if ! "$env_dir/bin/pip" install "${TORCH_INDEX[@]+"${TORCH_INDEX[@]}"}" "$@"; then
            if [[ ${#TORCH_INDEX[@]} -gt 0 ]]; then
                # Some networks block download.pytorch.org; PyPI carries the
                # same versions (CUDA-enabled, so a larger download).
                warn "  download.pytorch.org unreachable — retrying from PyPI ..."
                "$env_dir/bin/pip" install "$@" || return 1
            else
                return 1
            fi
        fi
    fi
    log "  installing $req ..."
    "$env_dir/bin/pip" install -r "$SCRIPT_DIR/$req" || return 1
}

# ── 3. Build the three environments ──────────────────────────────────────────
make_env demo    demo/requirements.txt          "${TORCH_MAIN[@]}" \
    || die "Failed to build the main environment."
make_env torch27 demo/requirements-torch27.txt  "${TORCH_27[@]}" \
    || die "Failed to build the Timbre/AWARE environment."
make_env tf212   demo/requirements-tf212.txt \
    || die "Failed to build the RobustDNN environment."

DEMO_PY="$ENVS_DIR/demo/bin/python"

# ── 4. ffmpeg (needed by the MP3-compression distortion) ─────────────────────
if command -v ffmpeg >/dev/null 2>&1; then
    log "ffmpeg found on PATH."
else
    log "ffmpeg not on PATH — installing a static build from PyPI ..."
    if "$ENVS_DIR/demo/bin/pip" install -q imageio-ffmpeg; then
        FFMPEG_BIN="$("$DEMO_PY" -c 'import imageio_ffmpeg,sys; sys.stdout.write(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null)"
        if [[ -n "${FFMPEG_BIN:-}" && -x "$FFMPEG_BIN" ]]; then
            ln -sf "$FFMPEG_BIN" "$ENVS_DIR/demo/bin/ffmpeg"
            log "  ffmpeg available via $ENVS_DIR/demo/bin/ffmpeg"
        else
            warn "  could not locate the bundled ffmpeg — MP3 compression will be skipped."
        fi
    else
        warn "  imageio-ffmpeg install failed — MP3 compression will be skipped."
    fi
fi

# ── 5. audiowmark (optional; needs C++ build dependencies) ───────────────────
AUDIOWMARK_BIN=""
if command -v audiowmark >/dev/null 2>&1; then
    AUDIOWMARK_BIN="$(command -v audiowmark)"
    log "audiowmark found on PATH."
elif [[ -x "$SCRIPT_DIR/third_party/audiowmark/bin/audiowmark" ]]; then
    AUDIOWMARK_BIN="$SCRIPT_DIR/third_party/audiowmark/bin/audiowmark"
    log "audiowmark already built locally."
elif command -v pkg-config >/dev/null 2>&1 \
     && pkg-config --exists fftw3f sndfile libgcrypt 2>/dev/null \
     && command -v g++ >/dev/null 2>&1 && command -v autoconf >/dev/null 2>&1; then
    log "Building audiowmark from source ..."
    (
        set -e
        rm -rf /tmp/audiowmark_build && mkdir -p /tmp/audiowmark_build
        git clone --depth 1 --branch 0.6.5 \
            https://github.com/swesterfeld/audiowmark.git /tmp/audiowmark_build/src
        cd /tmp/audiowmark_build/src
        ./autogen.sh && ./configure --prefix="$SCRIPT_DIR/third_party/audiowmark"
        make -j"$(nproc)" && make install-strip
    ) >/tmp/audiowmark_build.log 2>&1 \
        && AUDIOWMARK_BIN="$SCRIPT_DIR/third_party/audiowmark/bin/audiowmark" \
        && log "  built -> $AUDIOWMARK_BIN" \
        || warn "  build failed (see /tmp/audiowmark_build.log) — the audiowmark method will show as unavailable."
else
    warn "audiowmark build dependencies not found — that one method will show as unavailable."
    warn "  The other 9 methods are unaffected.  To enable it, ask an admin for:"
    warn "  build-essential autoconf automake libtool pkg-config libfftw3-dev"
    warn "  libsndfile1-dev libgcrypt20-dev libmpg123-dev libzita-resampler-dev"
fi

# ── 6. Environment file used to launch the demo ──────────────────────────────
ENV_FILE="$ENVS_DIR/demo.env"
{
    echo "export SOK_TIMBRE_PYTHON='$ENVS_DIR/torch27/bin/python'"
    echo "export SOK_AWARE_PYTHON='$ENVS_DIR/torch27/bin/python'"
    echo "export SOK_DNN_PYTHON='$ENVS_DIR/tf212/bin/python'"
    echo "export SOK_DEMO_TMPDIR='${TMPDIR:-/tmp}/sok_demo'"
    echo "export NO_TORCH_COMPILE=1"
    echo "export PATH='$ENVS_DIR/demo/bin':\"\$PATH\""
    [[ -n "$AUDIOWMARK_BIN" ]] && echo "export SOK_AUDIOWMARK_BIN='$AUDIOWMARK_BIN'"
} > "$ENV_FILE"
log "Wrote launch environment to $ENV_FILE"

# ── 7. Prefetch model checkpoints (best effort) ──────────────────────────────
log "Prefetching model checkpoints ..."
# shellcheck disable=SC1090
source "$ENV_FILE"
"$DEMO_PY" "$SCRIPT_DIR/demo/prefetch_models.py" || \
    warn "Prefetch reported problems — the demo will retry at runtime."

log ""
log "✅ Installation complete."
log "Start the demo any time with:"
log "  source $ENV_FILE && GRADIO_SERVER_PORT=$PORT $DEMO_PY demo/app.py"

if [[ "$LAUNCH" -eq 0 ]]; then
    exit 0
fi

log ""
log "Starting the demo on port $PORT (Ctrl-C to stop) ..."
log "If the server is remote, forward the port from your laptop:"
log "  ssh -L ${PORT}:localhost:${PORT} <user>@<this-host>"
log "then open http://localhost:${PORT}"
cd "$SCRIPT_DIR"
GRADIO_SERVER_PORT="$PORT" exec "$DEMO_PY" demo/app.py
