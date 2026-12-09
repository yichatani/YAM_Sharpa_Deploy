```bash
pip install pyrealsense2
python -c "import pyrealsense2 as rs; print('RealSense SDK OK')"
```



```bash
python - <<'PY'
import pyrealsense2 as rs

ctx = rs.context()
devices = ctx.query_devices()

print("Number of cameras:", len(devices))

for dev in devices:
    print("Name:", dev.get_info(rs.camera_info.name))
    print("Serial:", dev.get_info(rs.camera_info.serial_number))
    print("Firmware:", dev.get_info(rs.camera_info.firmware_version))
    print("USB:", dev.get_info(rs.camera_info.usb_type_descriptor))
PY
```

