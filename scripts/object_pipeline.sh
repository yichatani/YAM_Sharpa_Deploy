#!/usr/bin/env bash
# Known-object pipeline: capture with the RealSense -> SAM 3D mesh -> FoundationPose++ live tracking.
#
#   bash scripts/object_pipeline.sh block            # all three steps for object "block"
#
# Data goes to data/objects/<name>/ (capture) and data/objects/<name>/mesh/ (model).
# Steps that already have their output are skipped, so running it again for the same name goes
# straight to tracking. Redo a step with --recapture / --rebuild.
#
# Options:
#   --recapture            record again (deletes the old capture of this name, after asking)
#   --rebuild              build the mesh again
#   --only STEP[,STEP]     run only these steps: capture, build, track
#   --yes                  do not ask anything (no preview check before tracking)
#   --root DIR             data folder (default: <repo>/data/objects)
#   --capture-args "..."   extra arguments for scripts/capture_object.py
#   --build-args "..."     extra arguments for scripts/build_object_mesh.py  (e.g. "--seeds 0,1,2 --frame 10")
#   --track-args "..."     extra arguments for scripts/fpp_realsense_track.py (e.g. "--kalman")
#
# Keys: capture -- left/right click object/background, 's' start, 's' stop.
#       track   -- 'i' re-register, 'm' pick the object again, 'q' quit.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA="$ROOT/data/objects"
NAME=""
RECAPTURE=0; REBUILD=0; YES=0
ONLY="capture,build,track"
CAPTURE_ARGS=""; BUILD_ARGS=""; TRACK_ARGS=""
FP_ENV=foundationpose
S3D_ENV=sam3d

usage() { sed -n '2,23p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while [ $# -gt 0 ]; do
    case "$1" in
        -h|--help) usage ;;
        --recapture) RECAPTURE=1 ;;
        --rebuild) REBUILD=1 ;;
        --yes|-y) YES=1 ;;
        --only) ONLY="$2"; shift ;;
        --root) DATA="$2"; shift ;;
        --capture-args) CAPTURE_ARGS="$2"; shift ;;
        --build-args) BUILD_ARGS="$2"; shift ;;
        --track-args) TRACK_ARGS="$2"; shift ;;
        -*) echo "unknown option $1"; usage 1 ;;
        *) [ -z "$NAME" ] || { echo "only one object name"; usage 1; }; NAME="$1" ;;
    esac
    shift
done
[ -n "$NAME" ] || usage 1
case "$NAME" in */*|.|..) echo "object name must be a plain name, not a path"; exit 1 ;; esac

CAP="$DATA/$NAME"
MESH="$CAP/mesh"
want() { [[ ",$ONLY," == *",$1,"* ]]; }
ask() {  # ask "question" -> 0 for yes (default), 1 for no; always yes with --yes or without a terminal
    [ "$YES" = 1 ] && return 0
    [ -t 0 ] || return 0
    local a; read -r -p "$1 [Y/n] " a
    [[ -z "$a" || "$a" =~ ^[Yy] ]]
}
step() { echo; echo "==================== $* ===================="; }

# conda in a non-interactive shell; the envs' activate hooks set CUDA_HOME etc.
CONDA_BASE="$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")"
set +u
# shellcheck disable=SC1091
source "$CONDA_BASE/etc/profile.d/conda.sh"
set -u
use_env() { set +u; conda activate "$1"; set -u; }

cd "$ROOT"

# ------------------------------------------------------------------ 1. capture
if want capture; then
    if [ -f "$CAP/cam_K.txt" ] && [ "$RECAPTURE" = 0 ]; then
        step "1/3 capture: using existing $CAP ($(ls "$CAP/color" | wc -l) frames; --recapture to redo)"
    else
        if [ -d "$CAP" ] && [ -n "$(ls -A "$CAP" 2>/dev/null)" ]; then
            ask "Delete the old capture $CAP (and its mesh) and record again?" || { echo "stopped"; exit 1; }
            rm -rf "$CAP"
        fi
        step "1/3 capture -> $CAP"
        echo "left click = object, right click = background, 's' = start / stop recording"
        use_env "$FP_ENV"
        # shellcheck disable=SC2086
        python scripts/capture_object.py --out "$CAP" $CAPTURE_ARGS
        REBUILD=1
    fi
fi

# ------------------------------------------------------------------ 2. mesh
if want build; then
    [ -f "$CAP/cam_K.txt" ] || { echo "no capture in $CAP -- run the capture step first"; exit 1; }
    if [ -f "$MESH/model.obj" ] && [ "$REBUILD" = 0 ]; then
        step "2/3 mesh: using existing $MESH/model.obj (--rebuild to redo)"
    else
        step "2/3 mesh (SAM 3D) -> $MESH"
        use_env "$S3D_ENV"
        # shellcheck disable=SC2086
        python scripts/build_object_mesh.py "$CAP" --out "$MESH" $BUILD_ARGS
    fi
fi

# ------------------------------------------------------------------ 3. track
if want track; then
    [ -f "$MESH/model.obj" ] || { echo "no model in $MESH -- run the build step first"; exit 1; }
    if want build && [ "$YES" = 0 ] && [ -t 0 ]; then
        echo
        echo "Check the model: $MESH/preview.png"
        if [ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ] && command -v xdg-open >/dev/null; then
            xdg-open "$MESH/preview.png" >/dev/null 2>&1 &
        fi
        ask "Start live tracking with it?" || {
            echo "Not tracking. Try another frame/seed:  bash scripts/object_pipeline.sh $NAME --rebuild --build-args \"--seeds 0,1,2\""
            exit 0; }
    fi
    step "3/3 live tracking: $MESH/model.obj"
    echo "'i' = re-register, 'm' = pick the object again, 'q' = quit"
    use_env "$FP_ENV"
    # shellcheck disable=SC2086
    python scripts/fpp_realsense_track.py --mesh "$MESH/model.obj" $TRACK_ARGS
fi
