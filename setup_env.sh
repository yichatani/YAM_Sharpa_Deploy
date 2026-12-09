#!/usr/bin/env bash
# Build the combined "yam_sharpa" env at ./.venv (YAM arm + Sharpa hand + point-to-pose).
# Re-run any time; it is idempotent.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

SHARPA_SDK=/opt/sharpa-wave-sdk/python
SAM2_REPO=https://github.com/Gy920/segment-anything-2-real-time.git
SAM2_COMMIT=e3623cda3f748df999f76db663f08da7a884a820
SAM2_DIR="$ROOT/third_party/segment-anything-2-real-time"

# 1. Python deps from pyproject.toml / uv.lock
[ -d .venv ] || uv venv --python 3.11 --prompt yam_sharpa .venv
uv sync

SITE="$(.venv/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

# 2. Sharpa Wave SDK (system install from the .deb) -> on sys.path
[ -d "$SHARPA_SDK/sharpa" ] || { echo "Missing $SHARPA_SDK -- install the sharpa-wave-sdk .deb first"; exit 1; }
echo "$SHARPA_SDK" > "$SITE/sharpa_wave_sdk.pth"

# 3. SAM2 real-time fork (source on sys.path; its CUDA extension needs nvcc, which we skip)
if [ ! -d "$SAM2_DIR/.git" ]; then
    git clone "$SAM2_REPO" "$SAM2_DIR"
fi
git -C "$SAM2_DIR" fetch -q origin "$SAM2_COMMIT" 2>/dev/null || true
git -C "$SAM2_DIR" checkout -q "$SAM2_COMMIT"
echo "$SAM2_DIR" > "$SITE/sam2_realtime.pth"

# 4. point-to-pose (run from its repo root; it adds itself to sys.path) -- make it importable anywhere too
echo "$ROOT/point-to-pose" > "$SITE/point_to_pose.pth"

echo
echo "Done. Activate with:  source $ROOT/.venv/bin/activate"
