#!/usr/bin/env bash
# Build the "sam3d" conda env for SAM 3D Objects (image + mask [+ depth] -> textured 3D mesh), used
# by scripts/build_object_mesh.py to make the object model for FoundationPose++.
# Re-run any time; it is idempotent.
#
#   ./setup_sam3d_env.sh
#   conda activate sam3d
#
# Upstream (facebookresearch/sam-3d-objects) pins torch 2.5.1 + CUDA 12.1, which has no RTX 5090
# (sm_120) kernels. This env uses CUDA 12.8 + torch 2.7.1 like the other envs here, with the
# prebuilt cu128 kaolin / spconv / xformers wheels, and compiles pytorch3d + nvdiffrast for this GPU.
# Only what inference imports is installed (upstream's requirements.txt is the full training stack).
#
# Checkpoints are gated: request access at https://huggingface.co/facebook/sam-3d-objects, then
# `hf auth login` (in this env) and re-run this script to download them.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
S3D="$ROOT/third_party/sam-3d-objects"
S3D_COMMIT=f91db411c50efee93d8db7aeb323885650f6f722
ENV_NAME=sam3d
TORCH_INDEX=https://download.pytorch.org/whl/cu128
KAOLIN_LINKS=https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.7.1_cu128.html

# 0. Code
if [ ! -d "$S3D/.git" ]; then
    git clone https://github.com/facebookresearch/sam-3d-objects.git "$S3D"
fi
git -C "$S3D" fetch -q origin "$S3D_COMMIT" 2>/dev/null || true
git -C "$S3D" checkout -q "$S3D_COMMIT"

CONDA_BASE="$(conda info --base)"
ENV_PREFIX="$CONDA_BASE/envs/$ENV_NAME"
ARCH="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
ARCH="${ARCH:-12.0}"

# 1. Conda env: Python 3.11 (as upstream) + CUDA 12.8 toolchain for the extensions built below
if [ ! -x "$ENV_PREFIX/bin/python" ]; then
    conda create -y -n "$ENV_NAME" --override-channels -c conda-forge \
        python=3.11 pip cuda-version=12.8 cuda-nvcc cuda-cudart-dev cuda-cccl \
        libcublas-dev libcusparse-dev libcusolver-dev libcurand-dev cuda-profiler-api \
        cmake ninja git
fi

# While active: CUDA_HOME -> the env's CUDA 12.8, CUDA headers on CPATH, JIT builds for this GPU only
mkdir -p "$ENV_PREFIX/etc/conda/activate.d" "$ENV_PREFIX/etc/conda/deactivate.d"
cat > "$ENV_PREFIX/etc/conda/activate.d/zz_cuda_home.sh" <<'EOF'
export _S3D_OLD_CUDA_HOME="${CUDA_HOME-}"
export _S3D_OLD_CPATH="${CPATH-}"
export _S3D_OLD_ARCH="${TORCH_CUDA_ARCH_LIST-}"
export CUDA_HOME="$CONDA_PREFIX"
export CPATH="$CONDA_PREFIX/targets/x86_64-linux/include${CPATH:+:$CPATH}"
export TORCH_CUDA_ARCH_LIST="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1)"
[ -n "$TORCH_CUDA_ARCH_LIST" ] || export TORCH_CUDA_ARCH_LIST=12.0
EOF
cat > "$ENV_PREFIX/etc/conda/deactivate.d/zz_cuda_home.sh" <<'EOF'
if [ -n "${_S3D_OLD_CUDA_HOME-}" ]; then export CUDA_HOME="$_S3D_OLD_CUDA_HOME"; else unset CUDA_HOME; fi
if [ -n "${_S3D_OLD_CPATH-}" ]; then export CPATH="$_S3D_OLD_CPATH"; else unset CPATH; fi
if [ -n "${_S3D_OLD_ARCH-}" ]; then export TORCH_CUDA_ARCH_LIST="$_S3D_OLD_ARCH"; else unset TORCH_CUDA_ARCH_LIST; fi
unset _S3D_OLD_CUDA_HOME _S3D_OLD_CPATH _S3D_OLD_ARCH
EOF

set +u
source "$CONDA_BASE/etc/profile.d/conda.sh"
conda activate "$ENV_NAME"
set -u
export TORCH_CUDA_ARCH_LIST="$ARCH"
PY="$ENV_PREFIX/bin/python"
MAX_JOBS="$(( $(nproc) > 16 ? 16 : $(nproc) ))"
export MAX_JOBS

# 2. PyTorch + the prebuilt CUDA wheels that match it (all have sm_120 code).
#    SAM 3D uses torch SDPA attention by default; xformers is only a fallback, and its FlashAttention-3
#    kernel crashes on sm_120 ("flash_fwd_launch_template.h: invalid argument"), so
#    build_object_mesh.py switches FA3 off. lightning 2.3 needs pkg_resources -> setuptools<81.
"$PY" -m pip install torch==2.7.1 torchvision==0.22.1 "xformers==0.0.31.post1" --index-url "$TORCH_INDEX"
"$PY" -m pip install "kaolin==0.18.0" -f "$KAOLIN_LINKS"
"$PY" -m pip install "spconv-cu126==2.3.8"

# 3. Python deps imported on the inference path (versions from upstream's requirements where pinned)
"$PY" -m pip install \
    "setuptools<81" "numpy==1.26.4" scipy "pillow<12" tqdm pyyaml "safetensors" "huggingface-hub[cli]<1.0" \
    "hydra-core==1.3.2" "omegaconf==2.3.0" "loguru==0.7.2" "lightning==2.3.3" "timm==0.9.16" \
    einops "einops-exts==0.0.4" "roma==1.5.1" "easydict==1.13" "optree==0.14.1" astor \
    "opencv-python==4.9.0.80" "open3d==0.18.0" "trimesh>=4.4" "pymeshfix==0.17.0" "xatlas==0.0.9" \
    "igraph==0.11.8" plyfile imageio imageio-ffmpeg "scikit-image==0.23.1" matplotlib seaborn plotly \
    fvcore iopath "rootutils==1.0.7" jsonlines
"$PY" -m pip install --no-deps "MoGe @ git+https://github.com/microsoft/MoGe.git@a8c37341bc0325ca99b9d57981cc3bb2bd3e255b"
"$PY" -m pip install "utils3d @ git+https://github.com/EasternJournalist/utils3d.git@3913c65d81e05e47b9f367250cf8c0f7462a0900"

# 4. CUDA extensions, compiled for this GPU against the env's CUDA 12.8
"$PY" -c "import nvdiffrast" 2>/dev/null || \
    "$PY" -m pip install --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast.git"
"$PY" -c "import pytorch3d" 2>/dev/null || \
    FORCE_CUDA=1 "$PY" -m pip install --no-build-isolation \
        "git+https://github.com/facebookresearch/pytorch3d.git@75ebeeaea0908c5527e7b1e305fbc7681382db47"
"$PY" -c "import gsplat" 2>/dev/null || \
    "$PY" -m pip install --no-build-isolation \
        "git+https://github.com/nerfstudio-project/gsplat.git@2323de5905d5e90e035f792fe65bad0fedd413e7"

# 5. sam3d_objects itself (code only; its requirements are handled above) + upstream's hydra patch
"$PY" -m pip install --no-deps -e "$S3D"
HYDRA_DIR="$("$PY" -c 'import hydra, os; print(os.path.dirname(hydra.__file__))')"
if [ ! -f "$HYDRA_DIR/core/.sam3d_patched" ]; then   # replaces hydra/core/utils.py (hydra PR 2863)
    "$PY" "$S3D/patching/hydra" && touch "$HYDRA_DIR/core/.sam3d_patched"
fi

# 6. Checkpoints (gated on Hugging Face)
if [ ! -f "$S3D/checkpoints/hf/pipeline.yaml" ]; then
    if (cd "$S3D" && hf download --repo-type model --local-dir checkpoints/hf-download --max-workers 1 \
            facebook/sam-3d-objects); then
        mv "$S3D/checkpoints/hf-download/checkpoints" "$S3D/checkpoints/hf"
        rm -rf "$S3D/checkpoints/hf-download"
    else
        echo
        echo "!! Checkpoints not downloaded. Request access at https://huggingface.co/facebook/sam-3d-objects,"
        echo "   then:  conda activate $ENV_NAME && hf auth login  and re-run this script."
    fi
fi

echo
echo "Done. Activate with:  conda activate $ENV_NAME"
