import cv2
import numpy as np
import time
from picamera2 import Picamera2

# MATCH MAIN CONFIG
OFFSET_X = 0
OFFSET_Y = -35
HOLE_RADIUS = 35
DETECT_RADIUS = 110

cam = Picamera2()
config = cam.create_still_configuration(main={"size": (720, 720)})
cam.configure(config)
cam.start()
time.sleep(1)

print("📸 Capturing calibration frame...")

frame = cam.capture_array()
if frame is None or frame.size == 0:
    raise RuntimeError("❌ Camera returned empty frame")

h, w, _ = frame.shape
cx = (w // 2) + OFFSET_X
cy = (h // 2) + OFFSET_Y

# Draw hole zone (red)
cv2.circle(frame, (cx, cy), HOLE_RADIUS, (0, 0, 255), 2)

# Draw detection radius (green)
cv2.circle(frame, (cx, cy), DETECT_RADIUS, (0, 255, 0), 2)

# Mark center (blue dot)
cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)

out_path = "calibration_output.jpg"
cv2.imwrite(out_path, frame)

cam.stop()

print(f"✅ Saved {out_path}")
