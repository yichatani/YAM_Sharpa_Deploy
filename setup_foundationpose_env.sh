#!/usr/bin/env bash
# Build the "foundationpose" conda env for FoundationPose++ (./FoundationPose-plus-plus).
# Re-run any time; it is idempotent.
#
#   ./setup_foundationpose_env.sh
#   conda activate foundationpose
#
# Upstream only ships a CUDA 12.1 docker image / a py3.9 + CUDA 11.8 conda recipe, neither of which
# runs on an RTX 5090 (sm_120). This env uses CUDA 12.8 + torch 2.7.1 (same as yam_sharpa_co) and
# compiles nvdiffrast, pytorch3d and mycpp for this GPU.
#
# Installed: FoundationPose model-based tracking (mycpp, nvdiffrast, pytorch3d, warp) + Cutie
# (2D tracker) + the Kalman filter.  Skipped (optional upstream): kaolin + bundlesdf/mycuda
# (model-free setup only; mycuda is not even in the repo), Qwen2-VL and SAM-HQ (first-frame
# box/mask helpers -- use SAM2 or any other tool for the first-frame mask instead).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
FPP="$ROOT/FoundationPose-plus-plus"
FP="$FPP/FoundationPose"
ENV_NAME=foundationpose
TORCH_INDEX=https://download.pytorch.org/whl/cu128
FP_WEIGHTS_GDRIVE=https://drive.google.com/drive/folders/1DFezOAD0oD1BblsXVxqDsl8fj0qzB82i

[ -d "$FP" ] || { echo "Missing $FPP -- git clone https://github.com/teal024/FoundationPose-plus-plus.git first"; exit 1; }

CONDA_BASE="$(conda info --base)"
ENV_PREFIX="$CONDA_BASE/envs/$ENV_NAME"
ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
ARCH="${ARCH:-12.0}"

# 1. Conda env: Python 3.10 + CUDA 12.8 toolchain + C++ deps of mycpp (Eigen, Boost, pybind11)
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    conda create -y -n "$ENV_NAME" --override-channels -c conda-forge \
        python=3.10 pip cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-cccl \
        libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-profiler-api \
        cmake ninja eigen=3.4.0 libboost-devel pybind11
fi

# While active: CUDA_HOME -> the env's CUDA 12.8, CUDA headers on CPATH, JIT builds for this GPU only
mkdir -p "$ENV_PREFIX/etc/conda/activate.d" "$ENV_PREFIX/etc/conda/deactivate.d"
cat > "$ENV_PREFIX/etc/conda/activate.d/zz_cuda_home.sh" <<'EOF'
export _FP_OLD_CUDA_HOME="${CUDA_HOME-}"
export _FP_OLD_CPATH="${CPATH-}"
export _FP_OLD_ARCH="${TORCH_CUDA_ARCH_LIST-}"
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
[ -n "$TORCH_CUDA_ARCH_LIST" ] || export TORCH_CUDA_ARCH_LIST=12.0
EOF
cat > "$ENV_PREFIX/etc/conda/deactivate.d/zz_cuda_home.sh" <<'EOF'
if [ -n "${_FP_OLD_CUDA_HOME-}" ]; then export CUDA_HOME="$_FP_OLD_CUDA_HOME"; else unset CUDA_HOME; fi
if [ -n "${_FP_OLD_CPATH-}" ]; then export CPATH="$_FP_OLD_CPATH"; else unset CPATH; fi
if [ -n "${_FP_OLD_ARCH-}" ]; then export TORCH_CUDA_ARCH_LIST="$_FP_OLD_ARCH"; else unset TORCH_CUDA_ARCH_LIST; fi
unset _FP_OLD_CUDA_HOME _FP_OLD_CPATH _FP_OLD_ARCH
EOF

# Activate it here so cmake/nvcc pick up the env's compilers (conda's gcc) and CUDA
set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
set -u
export TORCH_CUDA_ARCH_LIST="$ARCH"
PY="$ENV_PREFIX/bin/python"

# 2. PyTorch (cu128 build: supports sm_120)
"$PY" -m pip install torch==2.7.1 torchvision==0.22.1 --index-url "$TORCH_INDEX"

# 3. Python deps actually imported by FoundationPose / FoundationPose++ / Cutie.
#    numpy stays 1.x: open3d 0.18 and numba 0.59 need it.
"$PY" -m pip install \
    "numpy==1.26.4" "scipy==1.12.0" "scikit-learn==1.4.1.post1" "scikit-image==0.22.0" \
    pyyaml "ruamel.yaml==0.18.6" h5py "numba==0.59.1" "pybind11==2.12.0" psutil tqdm \
    "imageio==2.34.0" "opencv-python==4.9.0.80" "open3d==0.18.0" "pandas<3" "matplotlib<3.10" \
    "trimesh==4.2.2" "xatlas==0.0.9" rtree "pyrender==0.1.45" \
    "omegaconf==2.3.0" pypng simplejson "roma==1.4.4" "transformations==2024.6.1" "joblib==1.3.2" \
    "kornia==0.7.2" "einops==0.7.0" "warp-lang==1.19.0" \
    fvcore iopath \
    "hydra-core>=1.3.2" hickle gitpython pycocotools requests easydict gdown \
    fastapi uvicorn pydantic

# 4. CUDA extensions, compiled for this GPU against the env's CUDA 12.8
"$PY" -c "import nvdiffrast" 2>/dev/null || \
    "$PY" -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
"$PY" -c "import pytorch3d" 2>/dev/null || \
    FORCE_CUDA=1 MAX_JOBS="$(( $(nproc) > 16 ? 16 : $(nproc) ))" \
    "$PY" -m pip install --no-build-isolation "git+https://github.com/facebookresearch/pytorch3d.git"

# 5. mycpp (pose-hypothesis clustering used by FoundationPose's first-frame registration)
rm -rf "$FP/mycpp/build" && mkdir -p "$FP/mycpp/build"
(cd "$FP/mycpp/build" && \
    cmake .. -DPYTHON_EXECUTABLE="$PY" -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)" \
        -DCMAKE_PREFIX_PATH="$ENV_PREFIX" && \
    make -j"$(nproc)")

# 6. Weights
#    Cutie (2D tracker) from its GitHub release -> FoundationPose-plus-plus/Cutie/weights
(cd "$FPP/Cutie" && "$PY" cutie/utils/download_models.py)
#    FoundationPose refiner + scorer -> FoundationPose/weights/<run>/{model_best.pth,config.yml}
if [ ! -f "$FP/weights/2023-10-28-18-33-37/model_best.pth" ] || [ ! -f "$FP/weights/2024-01-11-20-02-45/model_best.pth" ]; then
    mkdir -p "$FP/weights"
    (cd "$FP/weights" && "$PY" -m gdown --folder "$FP_WEIGHTS_GDRIVE" -O . ) || \
        echo "!! Could not download FoundationPose weights automatically. Download the two folders" \
             "from $FP_WEIGHTS_GDRIVE into $FP/weights/ by hand."
fi

# 7. Live RealSense tracking (scripts/fpp_realsense_track.py): pyrealsense2 + SAM2 for the click mask.
#    SAM2 is put on sys.path from the shared third_party clone instead of being installed: an install
#    would rebuild sam2/_C.so in that tree for py3.10 and break yam_sharpa_co (py3.11). The click mask
#    never uses _C (it is only for hole filling). Checkpoints: point-to-pose/checkpoints/sam2.1/.
"$PY" -m pip install "pyrealsense2==2.55.1.6486"
SAM2_DIR="$ROOT/third_party/segment-anything-2-real-time"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
if [ -d "$SAM2_DIR/sam2" ]; then
    echo "$SAM2_DIR" > "$SITE/sam2_realtime.pth"
else
    echo "!! $SAM2_DIR missing (setup_conda_env.sh clones it) -- the SAM2 click mask will not be available"
fi

echo
echo "Done. Activate with:  conda activate $ENV_NAME"
