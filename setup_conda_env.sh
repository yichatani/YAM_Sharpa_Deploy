#!/usr/bin/env bash
# Build the combined "yam_sharpa_co" conda env (YAM arm + Sharpa hand + point-to-pose).
# Conda counterpart of setup_env.sh (uv). Re-run any time; it is idempotent.
#
#   ./setup_conda_env.sh
#   conda activate yam_sharpa_co
#
# Python pins come from requirements-lock.txt (exported from uv.lock). torch is the cu128 build,
# so the env carries its own CUDA 12.8 nvcc (conda-forge) and sets CUDA_HOME to it on activate:
# PyTorch refuses to build extensions with a different CUDA major (system has 13.2).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

ENV_NAME=yam_sharpa_co
SHARPA_SDK=/opt/sharpa-wave-sdk/python
SAM2_REPO=https://github.com/Gy920/segment-anything-2-real-time.git
SAM2_COMMIT=e3623cda3f748df999f76db663f08da7a884a820
SAM2_DIR="$ROOT/third_party/segment-anything-2-real-time"
TORCH_INDEX=https://download.pytorch.org/whl/cu128

CONDA_BASE="$(conda info --base)"
ENV_PREFIX="$CONDA_BASE/envs/$ENV_NAME"
PY="$ENV_PREFIX/bin/python"

# 1. Conda env: Python 3.11 + CUDA 12.8 toolchain (headers/libs needed to compile torch extensions)
if [ ! -x "$PY" ]; then
    conda create -y -n "$ENV_NAME" --override-channels -c conda-forge \
        python=3.11 pip cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-cccl \
        libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-profiler-api cmake ninja
fi

# CUDA_HOME -> the env's CUDA 12.8 while active (restores the previous value on deactivate)
mkdir -p "$ENV_PREFIX/etc/conda/activate.d" "$ENV_PREFIX/etc/conda/deactivate.d"
cat > "$ENV_PREFIX/etc/conda/activate.d/zz_cuda_home.sh" <<'EOF'
export _YAM_OLD_CUDA_HOME="${CUDA_HOME-}"
export _YAM_OLD_CPATH="${CPATH-}"
export _YAM_OLD_ARCH="${TORCH_CUDA_ARCH_LIST-}"
export CUDA_HOME="$CONDA_PREFIX"
# JIT CUDA builds (gsplat, ...) target this GPU only; the all-arch default fails on old sm_5x/6x
export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
[ -n "$TORCH_CUDA_ARCH_LIST" ] || export TORCH_CUDA_ARCH_LIST=12.0
# conda-forge keeps CUDA headers under targets/; JIT builds (gsplat, pycuda) need them on CPATH
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
EOF
cat > "$ENV_PREFIX/etc/conda/deactivate.d/zz_cuda_home.sh" <<'EOF'
if [ -n "${_YAM_OLD_CUDA_HOME-}" ]; then export CUDA_HOME="$_YAM_OLD_CUDA_HOME"; else unset CUDA_HOME; fi
if [ -n "${_YAM_OLD_CPATH-}" ]; then export CPATH="$_YAM_OLD_CPATH"; else unset CPATH; fi
if [ -n "${_YAM_OLD_ARCH-}" ]; then export TORCH_CUDA_ARCH_LIST="$_YAM_OLD_ARCH"; else unset TORCH_CUDA_ARCH_LIST; fi
unset _YAM_OLD_CUDA_HOME _YAM_OLD_CPATH _YAM_OLD_ARCH
EOF

# 2. Python deps, pinned as in uv.lock (includes i2rt editable + i2rt-ecat)
"$PY" -m pip install -r requirements-lock.txt --extra-index-url "$TORCH_INDEX"

SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"

# 3. Sharpa Wave SDK (system install from the .deb) -> on sys.path
[ -d "$SHARPA_SDK/sharpa" ] || { echo "Missing $SHARPA_SDK -- install the sharpa-wave-sdk .deb first"; exit 1; }
echo "$SHARPA_SDK" > "$SITE/sharpa_wave_sdk.pth"

# 4. SAM2 real-time fork, installed with its CUDA extension (sam2._C) built for this GPU
if [ ! -d "$SAM2_DIR/.git" ]; then
    git clone "$SAM2_REPO" "$SAM2_DIR"
fi
git -C "$SAM2_DIR" fetch -q origin "$SAM2_COMMIT" 2>/dev/null || true
git -C "$SAM2_DIR" checkout -q "$SAM2_COMMIT"
rm -f "$SITE/sam2_realtime.pth"
ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1)"
CUDA_HOME="$ENV_PREFIX" PATH="$ENV_PREFIX/bin:$PATH" TORCH_CUDA_ARCH_LIST="${ARCH:-12.0}" \
    "$PY" -m pip install --no-build-isolation --no-deps -e "$SAM2_DIR"

# 5. Optional CUDA extras point-to-pose uses: pycuda (GPU TSDF fusion, sdf_use_gpu: true) and
#    nvdiffrast (mesh renderer for model-based tracking). Both compile against the env's CUDA 12.8.
CUDA_HOME="$ENV_PREFIX" PATH="$ENV_PREFIX/bin:$PATH" TORCH_CUDA_ARCH_LIST="${ARCH:-12.0}" \
CPATH="$ENV_PREFIX/targets/x86_64-linux/include" \
    "$PY" -m pip install --no-build-isolation pycuda==2025.1.2 "git+https://github.com/NVlabs/nvdiffrast.git"

#    gsplat (Gaussian-splat reconstruction / model-based tracking); compiles its CUDA code on first use.
"$PY" -m pip install gsplat pytorch_msssim nerfview splines scikit-learn

# 6. point-to-pose (run from its repo root; it adds itself to sys.path) -- make it importable anywhere too
echo "$ROOT/point-to-pose" > "$SITE/point_to_pose.pth"

echo
echo "Done. Activate with:  conda activate $ENV_NAME"
