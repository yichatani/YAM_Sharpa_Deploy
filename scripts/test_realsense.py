
import pyrealsense2 as rs
import numpy as np
import cv2

pipeline = rs.pipeline()
config = rs.config()

config.enable_stream(
    rs.stream.depth, 640, 480, rs.format.z16, 30
)
config.enable_stream(
    rs.stream.color, 640, 480, rs.format.bgr8, 30
)

profile = pipeline.start(config)
align = rs.align(rs.stream.color)

depth_scale = (
    profile.get_device()
    .first_depth_sensor()
    .get_depth_scale()
)

print("Depth scale:", depth_scale)

try:
    while True:
        frames = pipeline.wait_for_frames()
        frames = align.process(frames)

        depth_frame = frames.get_depth_frame()
        color_frame = frames.get_color_frame()

        if not depth_frame or not color_frame:
            continue

        depth = np.asanyarray(depth_frame.get_data())
        color = np.asanyarray(color_frame.get_data())

        depth_m = depth * depth_scale

        depth_colormap = cv2.applyColorMap(
            cv2.convertScaleAbs(depth_m, alpha=255),
            cv2.COLORMAP_JET
        )

        images = np.hstack((color, depth_colormap))
        cv2.imshow("RealSense D435", images)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    pipeline.stop()
    cv2.destroyAllWindows()
