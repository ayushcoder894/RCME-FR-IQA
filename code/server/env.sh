# Paths and settings of the server. Everything (environment, data, caches, weights, logs, results) stays inside the project folder
# RCME_HOME (default: the folder above the repository), which has to be on permanent storage. Nothing is kept in the home folder or /tmp.
here="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export RCME_ROOT="$here" RCME_HOME="${RCME_HOME:-$(dirname "$here")}"
export IQA_DATA="$RCME_HOME/data" VENV="$RCME_HOME/venv" TMPDIR="$RCME_HOME/cache/tmp"
export UV_INSTALL_DIR="$RCME_HOME/tools" UV_CACHE_DIR="$RCME_HOME/cache/uv" UV_PYTHON_INSTALL_DIR="$RCME_HOME/tools/python" UV_NO_MODIFY_PATH=1
export HF_HOME="$RCME_HOME/cache/hf" TORCH_HOME="$RCME_HOME/cache/torch" XDG_CACHE_HOME="$RCME_HOME/cache"
export COOL_EVERY=0 TORCH_THREADS=4 OMP_NUM_THREADS=4 LOADER_THREADS="${LOADER_THREADS:-16}" PYTHONUNBUFFERED=1 PYTHONIOENCODING=utf-8
unset PYTHONPATH
export PATH="$UV_INSTALL_DIR:$PATH"
mkdir -p "$RCME_HOME"/{tools,cache/tmp,data,logs}
PY="$VENV/bin/python"
