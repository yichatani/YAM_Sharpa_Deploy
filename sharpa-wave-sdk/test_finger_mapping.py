import sys
import time
import numpy as np

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager

manager = SharpaWaveManager.get_instance()
wave = None
started = False

fingers = ["Thumb", "Index", "Middle", "Ring", "Little"]
mapping = {}


def collect(duration):
    samples = [[] for _ in range(5)]
    last_ts = [None] * 5
    deadline = time.monotonic() + duration

    while time.monotonic() < deadline:
        for ch in range(5):
            frame = wave.fetch_tactile_frame(ch)

            if frame is None:
                continue

            ts = frame.get("ts")

            if ts is None or ts == last_ts[ch]:
                continue

            last_ts[ch] = ts

            dist = np.asarray(
                frame["content"]["DIST_FORCE"]
            ).reshape(60, 60, 3)

            samples[ch].append(
                np.linalg.norm(dist, axis=-1).max()
            )

        time.sleep(0.005)

    if any(len(s) == 0 for s in samples):
        raise RuntimeError("Missing tactile data")

    return np.array([
        np.percentile(s, 95) for s in samples
    ])


try:
    time.sleep(2)

    sns = manager.get_all_device_sn()

    if not sns:
        raise RuntimeError("No device found")

    wave = manager.connect(sns[0])
    started = wave.start()

    if not started:
        raise RuntimeError("Failed to start device")

    deadline = time.monotonic() + 15

    while not wave.is_tactile_ready():
        if time.monotonic() > deadline:
            raise TimeoutError("Tactile not ready")
        time.sleep(0.1)

    print("\nTactile ready!")

    for finger in fingers:
        while True:
            print(f"\n===== {finger.upper()} =====")

            input("Release all fingertips, then press Enter: ")

            baseline = collect(2.0)

            print("Baseline:", np.round(baseline, 4))

            input(f"Prepare to touch {finger}. Press Enter: ")

            print(f"Touch {finger} NOW for 3 seconds!",
                  flush=True)

            response = collect(3.0)
            delta = np.maximum(response - baseline, 0)

            ch = int(np.argmax(delta))

            print("Response:", np.round(response, 4))
            print("Delta:   ", np.round(delta, 4))
            print(f"Detected: {finger} -> Channel {ch}")
            print("Release fingertip.")

            if ch in mapping.values():
                print("WARNING: Channel already assigned.")
                print("Please repeat this finger.")
                continue

            answer = input("Accept mapping? [y/N]: ")

            if answer.lower() == "y":
                mapping[finger] = ch
                break

    print("\n===== FINAL FINGER CHANNEL MAPPING =====")

    for finger, ch in mapping.items():
        print(f"{finger:8s} -> Channel {ch}")

    print("\nPython dictionary:")
    print({k.lower(): v for k, v in mapping.items()})

    print("\nAll five channels uniquely mapped.")

except KeyboardInterrupt:
    print("\nTest interrupted.")

finally:
    try:
        if wave is not None and started:
            wave.stop()
    finally:
        manager.disconnect_all()
