import cv2
import numpy as np
import time
import os
import random
import psutil
import requests
from datetime import datetime
from gpiozero import DigitalOutputDevice, AngularServo
from gpiozero.pins.pigpio import PiGPIOFactory
from picamera2 import Picamera2
import tflite_runtime.interpreter as tflite
import dotenv
from collections import deque
from pythonosc.udp_client import SimpleUDPClient

osc = SimpleUDPClient("192.168.2.210", 12321)
missing_counter = 0
MISSING_THRESHOLD = 3
recent_detections = deque(maxlen=3)  # smooth false positives

dotenv.load_dotenv()

# ==============================
# CONFIGURATION
# ==============================
API_BASE = os.getenv("API_PROD")
API_KEY = os.getenv("API_KEY_PROD")
SAVE_DIR = "dataset"
SAVE = False
os.makedirs(SAVE_DIR, exist_ok=True)


# --- Detection tuning ---
OFFSET_X = 0
OFFSET_Y = -35
HOLE_RADIUS = 40
COIN_MIN = 50
COIN_MAX = 60
SEARCH_MARGIN = 32
EDGE_THRESHOLD = 18
MIN_EDGE_HITS = 50


print("Servo reliability version")

# --- GPIO ---
solenoid = DigitalOutputDevice(27)

# Use hardware-timed PWM via pigpiod
factory = PiGPIOFactory()  # pigpiod must be running!
servo = AngularServo(
    13,
    min_angle=0,
    max_angle=270,
    min_pulse_width=0.0005,
    max_pulse_width=0.0025,
    pin_factory=factory
)

# --- CAMERA ---
cam = Picamera2()
config = cam.create_still_configuration(main={"size": (720, 720)})
cam.configure(config)
cam.start()
time.sleep(1)

# --- MODEL ---
interpreter = tflite.Interpreter(model_path="/home/terence/flipperOnPi/trump_coin_modellast.tflite")
interpreter.allocate_tensors()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()
IMG_SIZE = (224, 224)

# ==============================
# HARDWARE CONTROL
# ==============================
def flip_coin():
    solenoid.on()
    time.sleep(0.04)
    solenoid.off()
    time.sleep(.1)

def recenter_iris():
    print("CPU load:", psutil.cpu_percent(interval=1))
    time.sleep(0.1)  # give pigpio some air
    servo.angle = 250
    time.sleep(1.3)
    servo.angle = 20
    time.sleep(1.3)

def capture_frame():
    frame = cam.capture_array()
    if frame is None or frame.size == 0:
        print("⛔ CAMERA DEAD")
    return frame

# ==============================
# COIN DETECTION & CLASSIFICATION
# ==============================
def detect_coin_position(frame, save_if_found=False, ts=None, debug=True):
    """
    Exposure-based coin presence detector
    - fixed crop
    - highlight area ratio
    Returns: (found, crop, (cx, cy, r))
    """

    crop = fixed_coin_crop(frame, pad=15)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    h, w = gray.shape
    cx, cy = w // 2, h // 2
    r = min(h, w) // 2 - 10

    # ---- EXPOSURE MASK ----
    # coin is VERY bright
    HIGHLIGHT_THRESH = 198     # tune once
    RATIO_THRESH = 0.31        # 45% of pixels bright

    bright = gray > HIGHLIGHT_THRESH
    bright_ratio = bright.sum() / bright.size

    # if debug:
    print(f"bright_ratio={bright_ratio:.2f}")

    coin_present = bright_ratio > RATIO_THRESH

    # stability smoothing (reuse your existing logic)
    recent_detections.append(coin_present)
    stable = recent_detections.count(True) >= 2

    if not coin_present:
        if debug:
            print("❌ No coin detected (exposure)")
        return False, None, (None, None, None)

    if not stable:
        if debug:
            print("⚪ Detection unstable")
        return False, None, (None, None, None)

    if save_if_found and ts:
        cv2.imwrite(os.path.join(SAVE_DIR, f"coin_{ts}.jpg"), crop)

    if debug:
        print("🟢 Coin detected (exposure mask)")

    return True, crop, (cx, cy, r)


def fixed_coin_crop(frame, pad=15):
    h, w = frame.shape[:2]
    cx = (w // 2) + OFFSET_X
    cy = (h // 2) + OFFSET_Y
    r = COIN_MAX

    x1 = max(cx - r - pad, 0)
    x2 = min(cx + r + pad, w)
    y1 = max(cy - r - pad, 0)
    y2 = min(cy + r + pad, h)

    return frame[y1:y2, x1:x2]

def classify_coin(img):
    resized = cv2.resize(img, IMG_SIZE)
    normalized = resized.astype("float32") / 255.0
    expanded = np.expand_dims(normalized, axis=0)
    interpreter.set_tensor(input_details[0]['index'], expanded)
    interpreter.invoke()
    preds = interpreter.get_tensor(output_details[0]['index'])[0]
    labels = ["heads", "tails"]
    label = labels[int(np.argmax(preds))]
    conf = float(np.max(preds))
    return label, conf

# ==============================
# API HELPERS
# ==============================

def api_get(path, headers=None, params=None):
    try:
        r = requests.get(
            f"{API_BASE}{path}",
            headers=headers or {},
            params=params or {},
            timeout=5
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print("⛔ API GET FAIL:", e)
        return {"status": "paused", "round_id": None}

def api_post(path, payload=None, headers=None):
    try:
        r = requests.post(
            f"{API_BASE}{path}",
            json=payload or {},
            headers=headers or {},
            timeout=5
        )
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print("⛔ API POST FAIL:", e)
        return None

# ==============================
# MAIN LOOP
# ==============================
print("Starting autonomous flipper loop...")
flip_count = 0

try:
    recenter_iris()
    print('initial recenter done')

    while True:

        # 3️⃣ Backend gave a round → NOW check for coin
        frame = capture_frame()
        present, _, _ = detect_coin_position(frame)

        if not present:
            missing_counter += 1
            print(f"⚠️ No coin detected... ({missing_counter}/{MISSING_THRESHOLD})")

            if missing_counter >= MISSING_THRESHOLD:
                print("⛔ Coin missing for too long — entering maintenance mode")
                osc.send_message("/location/6/0/2/press", None)
                timestamp = datetime.now().strftime("%H-%M-%S")
                debug_path = f"missing_{timestamp}.jpg"
                # cv2.imwrite(debug_path, frame)
                # print(f"📸 Saved debug image: {debug_path}")
                missing_counter = 0  # reset so it doesn't spam
            else:
                # don't trigger maintenance yet
                osc.send_message("/location/6/0/1/press", None)

            time.sleep(1)
            continue
        else:
            # reset counter when coin is found
            missing_counter = 0

        # 1️⃣ Ask backend for next round
        print("🔁 Getting next round...")
        next_round = api_get("/round/next", headers={"X-API-Key": API_KEY})
        status = next_round.get("status")
        round_id = next_round.get("round_id")
        osc.send_message("/location/6/0/1/press", None)
        time.sleep(5)

        if status == "paused" or not round_id:
            print("⏸ Machine paused… waiting without capturing")
            osc.send_message("/location/6/0/2/press", None)
            time.sleep(1.5)
            continue
        else :
            osc.send_message("/location/6/0/3/press", None)

        # 4️⃣ Coin is visible → NOW we can safely mark ready
        print(f"✅ Ready for round {round_id}")
        api_post(f"/round/{round_id}/ready", {
            "status": "ready",
            "timestamp": datetime.utcnow().isoformat()
        }, headers={"X-API-Key": API_KEY})

        # 3️⃣ Flip
        time.sleep(2)
        flip_coin()
        print("🪙 Coin flipped!")
        time.sleep(1.5)
        osc.send_message("/location/6/0/0/press", None)
        attempt = 1
        max_attempts = 4
        present = False
        crop = None

        while attempt <= max_attempts:
            print(f"🔄 Recenter attempt {attempt}/{max_attempts}")
            recenter_iris()

            frame_after = capture_frame()
            present, crop, _ = detect_coin_position(frame_after, debug=False)

            if present:
                print(f"✅ Servo aligned after attempt {attempt}")
                recenter_iris()
                print("✅ Final recenter after successful alignment")
                break

            attempt += 1

        if not present:
            missing_counter += 1
            print(f"❌ No coin found after flip... ({missing_counter}/{MISSING_THRESHOLD})")

            if missing_counter >= MISSING_THRESHOLD:
                print("⛔ Cancelling round after repeated failures")
                api_post(f"/round/{round_id}/cancelled", {
                    "reason": "coin_not_detected",
                    "timestamp": datetime.utcnow().isoformat()
                }, headers={"X-API-Key": API_KEY})
                osc.send_message("/location/6/0/2/press", None)
                missing_counter = 0
                continue
            else:
                # Give servo a bit of time to re-settle and try again
                time.sleep(0.5)
                continue
        else:
            missing_counter = 0


        ts = datetime.now().strftime("%M%S")
        # 🔍 Presence check still REQUIRED
        present, _, _ = detect_coin_position(frame_after, debug=False)

        if not present:
            print("❌ No coin found after flip, cancelling round.")
            api_post(f"/round/{round_id}/cancelled", {
                "reason": "coin_not_detected",
                "timestamp": datetime.utcnow().isoformat()
            }, headers={"X-API-Key": API_KEY})
            osc.send_message("/location/6/0/2/press", None)
            continue

        # 🎯 Coin present + recentered → fixed crop
        coin_crop = fixed_coin_crop(frame_after)

        result, conf = classify_coin(coin_crop)
        print(f"🪙 Round {round_id} → {result.upper()} ({conf:.2f})")
        if SAVE:
            save_name = f"{result}_{ts}.jpg"
            save_path = os.path.join(SAVE_DIR, save_name)
            cv2.imwrite(save_path, coin_crop)
            print(f"💾 Saved {save_path}")

        # 5️⃣ Submit result
        api_post(f"/round/{round_id}/result", {
            "result": result,
            "confidence_score": conf,
            "timestamp": datetime.utcnow().isoformat()
        }, headers={"X-API-Key": API_KEY})

        flip_count += 1

        # 6️⃣ Pause before next round
        
        # 🧊 Every 100 flips, cooldown break
        if flip_count % 100 == 0 and flip_count > 0:
            print("💤 Cooling servo for 60 s...")
            servo.value = None
            time.sleep(30)
        else:
            time.sleep(2)

except KeyboardInterrupt:
    print("🛑 Interrupted. Cleaning up...")
finally:
    solenoid.close()
    servo.close()
    cam.stop()
