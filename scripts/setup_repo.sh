#!/usr/bin/env bash
# =============================================================================
# setup_repo.sh
# Scaffolds the full ai-table-reasoning directory tree and installs the
# package in editable mode.
#
# Usage:
#   chmod +x scripts/setup_repo.sh
#   ./scripts/setup_repo.sh            # scaffold in current directory
#   ./scripts/setup_repo.sh /path/to/  # scaffold at a custom root
# =============================================================================
set -euo pipefail

PROJECT_ROOT="${1:-.}"

# ── Directories ───────────────────────────────────────────────────────────────
declare -a DIRS=(
    "configs"
    "data/raw"
    "data/processed/tables"
    "notebooks"
    "src/data_modules"
    "src/models"
    "src/utils"
    "scripts"
    "tests"
)

# ── Python packages (need __init__.py) ───────────────────────────────────────
declare -a PKG_DIRS=(
    "src"
    "src/data_modules"
    "src/models"
    "src/utils"
    "tests"
)

echo "==> Scaffolding project at: $(realpath "${PROJECT_ROOT}")"

for dir in "${DIRS[@]}"; do
    mkdir -p "${PROJECT_ROOT}/${dir}"
    echo "    [DIR]  ${dir}/"
done

for dir in "${PKG_DIRS[@]}"; do
    init="${PROJECT_ROOT}/${dir}/__init__.py"
    if [[ ! -f "${init}" ]]; then
        touch "${init}"
        echo "    [FILE] ${dir}/__init__.py"
    fi
done

# ── Placeholder stub files (only if absent) ───────────────────────────────────
declare -A STUBS=(
    ["configs/config.yaml"]="# Hydra base config — see configs/config.yaml"
    ["scripts/train.py"]="# Training entry point — see scripts/train.py"
    ["tests/test_data_loading.py"]="# Unit tests — see tests/test_data_loading.py"
    [".gitignore"]="__pycache__/
*.pyc
.hydra/
outputs/
multirun/
*.egg-info/
.env
data/raw/*
data/processed/*
!data/raw/.gitkeep
!data/processed/.gitkeep
!data/processed/tables/.gitkeep
"
)

for stub_path in "${!STUBS[@]}"; do
    full_path="${PROJECT_ROOT}/${stub_path}"
    if [[ ! -f "${full_path}" ]]; then
        echo "${STUBS[${stub_path}]}" > "${full_path}"
        echo "    [FILE] ${stub_path}"
    fi
done

# ── Git-keep files so data dirs are tracked ───────────────────────────────────
touch "${PROJECT_ROOT}/data/raw/.gitkeep"
touch "${PROJECT_ROOT}/data/processed/.gitkeep"
touch "${PROJECT_ROOT}/data/processed/tables/.gitkeep"

# ── Optional: install package in editable mode ────────────────────────────────
if [[ -f "${PROJECT_ROOT}/pyproject.toml" ]] || [[ -f "${PROJECT_ROOT}/setup.cfg" ]]; then
    echo "==> Installing package in editable mode..."
    pip install -e "${PROJECT_ROOT}" --quiet
fi

echo ""
echo "==> Scaffold complete. Run 'tree ${PROJECT_ROOT}' to verify."
