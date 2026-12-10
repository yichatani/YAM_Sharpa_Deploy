### Object Pipeline

```bash
# 1. 采集（foundationpose 环境）：点物体，按 s 开始，再按 s 结束；默认 1280x720
conda activate foundationpose
python scripts/capture_object.py --out data/objects/block

# 2. 建模（sam3d 环境）：默认用第 0 帧；可用 --frame 换帧，--seeds 0,1,2 生成 3 次取拟合最好的
conda activate sam3d
python scripts/build_object_mesh.py data/objects/block      # 看 data/objects/block/mesh/preview.png

# 3. 实时跟踪
conda activate foundationpose
python scripts/fpp_realsense_track.py --mesh data/objects/block/mesh/model.obj

```

```bash
# Use bash to set all in one file
bash scripts/object_pipeline.sh block                  # 已采集、已建模 -> 直接跟踪
bash scripts/object_pipeline.sh block --rebuild --build-args "--seeds 0,1,2 --frame 10"   # 换帧或多生成几次重建
bash scripts/object_pipeline.sh block --recapture      # 重新采集（会先问是否删除旧数据）
bash scripts/object_pipeline.sh block --only track --track-args "--kalman"               # 只跟踪，加卡尔曼滤波
bash scripts/object_pipeline.sh --help
```

<!-- 
To scan your object and track it:
```bash
cd /data/yicheng/YAM_Sharpa_Deploy/point-to-pose
conda activate yam_sharpa_co

# 1+2. capture (click object, 's', slowly show all sides, 'q') -> trains automatically
python examples/realsense_tracking/reconstruction/run.py --name my_obj

# 3. set model_tracking.params.gsplat_path: debug/my_obj/gaussians.pt in
#    configs/realsense/model_tracking_gsplat.yaml, then:
python examples/realsense_tracking/reconstruction/view_gaussians.py   # optional: inspect the splat
python examples/model_based_tracking/realsense_tracking_model.py --config configs/realsense/model_tracking_gsplat.yaml
```



```bash
conda activate yam_sharpa_co
cd /data/yicheng/YAM_Sharpa_Deploy/point-to-pose

0. Environment (one-time, or to rebuild)

cd /data/yicheng/YAM_Sharpa_Deploy
./setup_conda_env.sh                 # creates/updates yam_sharpa_co (safe to re-run)
conda activate yam_sharpa_co
echo $CUDA_HOME $TORCH_CUDA_ARCH_LIST   # should show .../envs/yam_sharpa_co  12.0
If you activated the env before a setup change, run conda deactivate && conda activate yam_sharpa_co to pick up the new settings.

1. Model-free tracking (no model needed)

# 2D overlay, fast config (SAM2.1 small, TAPIR 256)
python examples/realsense_tracking/realsense_tracking.py

# with the 3D viewer; high-quality config (SAM2.1 large, TAPIR 512)
python examples/realsense_tracking/realsense_tracking_3d.py \
    --config configs/realsense/default_high_res.yaml \
    --viz-config configs/visualization/pose_3d_demo.yaml
Controls: left click marks the object, right click excludes background, n starts the next object, s starts tracking, b re-measures the box, r resets the points, q quits.
the next object, s starts tracking, b re-measures the box, r resets the points, q quits.

2. Scan an object into a Gaussian splat

# capture (click object, 's', slowly show every side, 'q') -> trains automatically
python examples/realsense_tracking/reconstruction/run.py --name realsense_box2

# re-train only, from an existing capture (no re-capture)
python examples/realsense_tracking/reconstruction/train_gaussians.py \
    --config configs/reconstruct/export_test.yaml \
    --results_path debug/realsense_box2
The output is debug/<name>/gaussians.pt.

3. Inspect the splat

python examples/realsense_tracking/reconstruction/view_gaussians.py \
    --checkpoint debug/realsense_box/gaussians_aligned.pt
# open http://localhost:8080 (use a normal browser if VS Code's shows a blank page)

4. Align a box-shaped splat to its faces

python scripts/align_splat_to_box.py debug/realsense_box/gaussians.pt
# look at debug/realsense_box/gaussians_aligned_views.png, then optionally choose which face is +x:
python scripts/align_splat_to_box.py debug/realsense_box/gaussians.pt --extra-rot z90
The output is gaussians_aligned.pt, plus gaussians_box_alignment.npy and the preview image.

5. Model-based tracking

# with your splat (config already p
python examples/model_based_tracking/realsense_tracking_model.py \
    --config configs/realsense/model_tracking_gsplat.yaml

# with a bundled mesh (YCB mustard bottle; change mesh_path for other objects in assets/)
python examples/model_based_tracking/realsense_tracking_model.py \
    --config configs/realsense/model_tracking.yaml
Add --viser for a 3D debug view. The steps: aim the square crop at the object and click to lock it, wait while it renders the model, click the object for SAM2 and press s, then it tracks.

For a new scan

1. Run step 2 with a new --name.
2. Run step 4 on debug/<name>/gaussians.pt.
3. Set model_tracking.params.gsplat_path: debug/<name>/gaussians_aligned.pt in configs/realsense/model_tracking_gsplat.yaml.
4. Run step 5. page)
``` -->
