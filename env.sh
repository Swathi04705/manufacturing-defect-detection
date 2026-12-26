# Run `source env.sh` from the project folder, once in every new Terminal window.
# It only affects that window. Nothing outside the project folder is changed.

if [ ! -f "$PWD/pyproject.toml" ] || [ ! -f "$PWD/uv.lock" ]; then
    echo "Please cd into the defect-detection folder first, then run: source env.sh"
else
    # Use the project's own copy of uv.
    export PATH="$PWD/.tools:$PATH"

    # Keep Python itself, the download cache and the environment in this folder.
    export UV_PYTHON_INSTALL_DIR="$PWD/.uv/python"
    export UV_CACHE_DIR="$PWD/.uv/cache"
    export UV_PROJECT_ENVIRONMENT="$PWD/.venv"
    export UV_PYTHON_PREFERENCE="only-managed"
    export UV_PYTHON_INSTALL_BIN=0   # do not add a python3.12 command to ~/.local/bin

    # Ignore any other Python that is active in this window.
    unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX
    export PYTHONNOUSERSITE=1

    # Operations that MPS cannot run must fail visibly, not move to the CPU.
    unset PYTORCH_ENABLE_MPS_FALLBACK
    # Leave PyTorch's own memory settings at their defaults.
    unset PYTORCH_MPS_HIGH_WATERMARK_RATIO PYTORCH_MPS_LOW_WATERMARK_RATIO

    echo "Project environment variables are set for this window: $PWD"
fi
