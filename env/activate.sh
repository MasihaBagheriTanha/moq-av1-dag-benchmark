#!/usr/bin/env bash
# Activate isolated CPU-only moq-killtest Conda environment and export libaom runtime path.

if [ -f /usr/local/miniconda3/etc/profile.d/conda.sh ]; then
    # shellcheck disable=SC1091
    source /usr/local/miniconda3/etc/profile.d/conda.sh
elif command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    # shellcheck disable=SC1091
    source "${CONDA_BASE}/etc/profile.d/conda.sh"
else
    echo "ERROR: conda not found in PATH or /usr/local/miniconda3" >&2
    return 1 2>/dev/null || exit 1
fi

conda activate moq-killtest
export LD_LIBRARY_PATH="${CONDA_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
