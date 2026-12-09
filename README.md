# YAM_Sharpa_Deploy
## Layout

| Dir | What | Own env |
| --- | --- | --- |
| `i2rt/` | YAM arm driver (upstream i2rt + local changes) | `cd i2rt && uv sync` → `i2rt/.venv` |
| `sharpa-wave-sdk/` | Sharpa Wave hand scripts (SDK itself lives in `/opt/sharpa-wave-sdk`) | `sharpa-wave-sdk/.venv` (py3.11, SDK linked via `.pth`) |
| `point-to-pose/` | 6D object pose perception | see its README (conda `point2pose`) |

## Combined env: `yam_sharpa`

```bash
./setup_env.sh                 # uv sync + link Sharpa SDK, SAM2 fork, point-to-pose
source .venv/bin/activate      # prompt shows (yam_sharpa)
```

Contains i2rt (+EtherCAT), the Sharpa SDK, pyrealsense2 and the full point-to-pose stack
(torch 2.7.1+cu128 for the RTX 5090, SAM2 real-time, LightGlue, tapnet). Because the Sharpa SDK is
already on the path, `sys.path.insert(0, "/opt/sharpa-wave-sdk/python")` is no longer needed.

## Vendored upstream sources

| Dir | Upstream | Commit |
| --- | --- | --- |
| `i2rt/` | https://github.com/i2rt-robotics/i2rt.git | `efd1e43` |
| `sharpa-wave-sdk/` | https://github.com/sharpa-robotics/sharpa-wave-sdk.git | `1c48c44` |
| `point-to-pose/` | https://github.com/tzuyuan/point-to-pose.git | `5185622` |
