##### Discover Sharpa:

```bash
python3 <<'PY'
import sys
import time

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager

manager = SharpaWaveManager.get_instance()

time.sleep(2)

sns = manager.get_all_device_sn()

print("Detected devices:", sns)
print("Number of devices:", len(sns))

manager.disconnect_all()
PY
```



##### Read Joint States

```bash
python3 <<'PY'
import sys
import time

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager, SharpaWaveConfig

manager = SharpaWaveManager.get_instance()
wave = None
started = False

try:
    time.sleep(2)

    sns = manager.get_all_device_sn()
    print("Detected devices:", sns)

    if not sns:
        raise RuntimeError("No device found")

    config = SharpaWaveConfig()
    config.disable_tactile = True

    wave = manager.connect(sns[0], config)

    started = wave.start()
    if not started:
        raise RuntimeError("Failed to start device")

    deadline = time.monotonic() + 10

    while not wave.is_hand_ready():
        if time.monotonic() > deadline:
            raise TimeoutError("Hand is not ready")
        time.sleep(0.2)

    time.sleep(0.5)

    state = wave.get_states()

    print("\n===== Joint States =====")
    print("Timestamp:", state.timestamp)
    print("Sequence:", state.sequence)
    print("Angles:", state.angles)
    print("Velocities:", state.velocities)
    print("Torques:", state.torques)
    print("Number of joints:", len(state.angles))

finally:
    try:
        if wave is not None and started:
            wave.stop()
    finally:
        manager.disconnect_all()
PY
```



##### Tactile Data Reading

```bash

python <<'PY'
import sys
import time
import numpy as np

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager

manager = SharpaWaveManager.get_instance()
wave = None
started = False

try:
    time.sleep(2)

    sns = manager.get_all_device_sn()
    print("Detected devices:", sns)

    if not sns:
        raise RuntimeError("No device found")

    wave = manager.connect(sns[0])

    started = wave.start()

    if not started:
        raise RuntimeError("Failed to start device")

    print("Hand variant:", wave.get_hand_variant())

    deadline = time.monotonic() + 15

    while not wave.is_tactile_ready():
        if time.monotonic() > deadline:
            raise TimeoutError("Tactile not ready")
        time.sleep(0.1)

    print("Tactile ready!")

    for ch in range(5):
        frame = None
        deadline = time.monotonic() + 3

        while frame is None and time.monotonic() < deadline:
            frame = wave.fetch_tactile_frame(ch)
            if frame is None:
                time.sleep(0.01)

        print(f"\n===== Channel {ch} =====")

        if frame is None:
            print("No frame received")
            continue

        print("Timestamp:", frame.get("ts"))
        print("SDK shapes:", frame.get("shape"))

        for key, value in frame["content"].items():
            if value is None:
                continue

            arr = np.asarray(value)

            print(f"{key}:")
            print("  Shape:", arr.shape)
            print("  Dtype:", arr.dtype)

            if arr.size and np.issubdtype(arr.dtype, np.number):
                print("  Min:", arr.min())
                print("  Max:", arr.max())
                print("  Mean:", arr.mean())

            if key == "F6":
                print("  Values:", arr)

finally:
    try:
        if wave is not None and started:
            wave.stop()
    finally:
        manager.disconnect_all()

PY

```



##### Tactile Response to Contact

```bash

python <<'PY'
import sys
import time
import numpy as np

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager

manager = SharpaWaveManager.get_instance()
wave = None

try:
    time.sleep(2)

    sns = manager.get_all_device_sn()
    if not sns:
        raise RuntimeError("No device found")

    wave = manager.connect(sns[0])

    if not wave.start():
        raise RuntimeError("Failed to start")

    deadline = time.monotonic() + 15

    while not wave.is_tactile_ready():
        if time.monotonic() > deadline:
            raise TimeoutError("Tactile not ready")
        time.sleep(0.1)

    print("\nTactile ready!")
    print("Press Ctrl+C to stop.\n")

    last_ts = [None] * 5
    counts = np.zeros(5, dtype=int)

    f6_norm = np.zeros(5)
    dist_max = np.zeros(5)

    t_report = time.monotonic()

    while True:
        for ch in range(5):
            frame = wave.fetch_tactile_frame(ch)

            if frame is None:
                continue

            ts = frame.get("ts")

            if ts is None or ts == last_ts[ch]:
                continue

            last_ts[ch] = ts
            counts[ch] += 1

            content = frame["content"]

            f6 = np.asarray(
                content["F6"]
            ).reshape(6)

            dist = np.asarray(
                content["DIST_FORCE"]
            ).reshape(60, 60, 3)

            f6_norm[ch] = np.linalg.norm(f6[:3])

            dist_max[ch] = np.linalg.norm(
                dist, axis=-1
            ).max()

        now = time.monotonic()
        elapsed = now - t_report

        if elapsed >= 1.0:
            fps = counts / elapsed

            print(
                "F6[:3] norm:",
                np.round(f6_norm, 4),
                "| Dist max:",
                np.round(dist_max, 4),
                "| FPS:",
                np.round(fps, 1),
                flush=True
            )

            counts[:] = 0
            t_report = now

        time.sleep(0.002)

except KeyboardInterrupt:
    print("\nStopping test...")

finally:
    try:
        if wave is not None:
            wave.stop()
    finally:
        manager.disconnect_all()
PY

```



##### Tactile Calibration

```bash

python <<'PY'
import sys
import time

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager

manager = SharpaWaveManager.get_instance()
wave = None
started = False

try:
    time.sleep(2)

    sns = manager.get_all_device_sn()

    if not sns:
        raise RuntimeError("No device found")

    print("Detected devices:", sns)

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
    print("Keep all fingertips stationary and contact-free.")

    time.sleep(5)

    print("\nStarting tactile calibration...")

    ok = wave.calib_tactile(20, 10)

    print("Calibration result:", ok)

    if ok:
        print("Tactile calibration successful!")
    else:
        print("Tactile calibration failed!")

finally:
    try:
        if wave is not None and started:
            wave.stop()
    finally:
        manager.disconnect_all()
PY

```



##### Finger Channel Mapping

```bash

cat > test_finger_mapping.py <<'PY'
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
PY

```

Python dictionary:
{'thumb': 4, 'index': 3, 'middle': 2, 'ring': 1, 'little': 0}





##### Joint Observation Frequency

```bash

python <<'PY'
import sys
import time
import numpy as np

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import SharpaWaveManager, SharpaWaveConfig

manager = SharpaWaveManager.get_instance()
wave = None
started = False

try:
    time.sleep(2)

    sns = manager.get_all_device_sn()

    if not sns:
        raise RuntimeError("No device found")

    config = SharpaWaveConfig()
    config.disable_tactile = True

    wave = manager.connect(sns[0], config)
    started = wave.start()

    if not started:
        raise RuntimeError("Failed to start device")

    deadline = time.monotonic() + 10

    while not wave.is_hand_ready():
        if time.monotonic() > deadline:
            raise TimeoutError("Hand not ready")
        time.sleep(0.1)

    print("\nHand ready!")
    print("Testing joint observation frequency for 10 seconds.\n")

    duration = 10.0
    t_start = time.perf_counter()
    t_report = t_start

    last_seq = None
    last_ts = None

    total_reads = 0
    total_unique = 0
    total_skipped = 0
    sequence_resets = 0

    reads = 0
    unique = 0
    skipped = 0

    intervals = []
    read_times = []

    while time.perf_counter() - t_start < duration:

        t0 = time.perf_counter()
        state = wave.get_states()
        t1 = time.perf_counter()

        reads += 1
        total_reads += 1
        read_times.append(t1 - t0)

        seq = int(state.sequence)
        ts = int(state.timestamp)

        if seq != last_seq:

            unique += 1
            total_unique += 1

            if last_seq is not None:
                diff = seq - last_seq

                if diff > 1:
                    skipped += diff - 1
                    total_skipped += diff - 1

                elif diff < 0:
                    sequence_resets += 1

                if diff == 1 and ts > last_ts:
                    intervals.append(ts - last_ts)

            last_seq = seq
            last_ts = ts

        now = time.perf_counter()
        elapsed = now - t_report

        if elapsed >= 1.0:

            print(
                f"Joint FPS: {unique / elapsed:7.2f} | "
                f"Read calls/s: {reads / elapsed:9.2f} | "
                f"Skipped seq: {skipped:4d} | "
                f"Sequence: {seq}",
                flush=True
            )

            reads = 0
            unique = 0
            skipped = 0
            t_report = now

        time.sleep(0.0002)

    elapsed = time.perf_counter() - t_start

    print("\n========== TEST SUMMARY ==========")
    print(f"Duration:            {elapsed:.3f} s")
    print(f"Total read calls:    {total_reads}")
    print(f"Unique joint states: {total_unique}")
    print(f"Average joint FPS:   {total_unique / elapsed:.2f}")
    print(f"Average read calls/s:{total_reads / elapsed:.2f}")
    print(f"Skipped sequences:   {total_skipped}")
    print(f"Sequence resets:     {sequence_resets}")

    print(
        f"Mean get_states time: "
        f"{np.mean(read_times) * 1e6:.2f} us"
    )

    if intervals:
        dt = np.asarray(intervals)

        print("\nDevice timestamp intervals (raw units):")
        print(f"Mean:   {dt.mean():.2f}")
        print(f"Median: {np.median(dt):.2f}")
        print(f"Std:    {dt.std():.2f}")
        print(f"Min:    {dt.min():.2f}")
        print(f"Max:    {dt.max():.2f}")

    state = wave.get_states()

    print("\n========== JOINT STATE ==========")

    angles = np.asarray(state.angles)
    velocities = np.asarray(state.velocities)
    torques = np.asarray(state.torques)

    print("Angles shape:    ", angles.shape)
    print("Velocities shape:", velocities.shape)
    print("Torques shape:   ", torques.shape)

    print("\nAngles:\n", np.round(angles, 6))
    print("\nVelocities:\n", np.round(velocities, 6))
    print("\nTorques:\n", np.round(torques, 6))

    print("\nAll angles finite:    ", np.isfinite(angles).all())
    print("All velocities finite:", np.isfinite(velocities).all())
    print("All torques finite:   ", np.isfinite(torques).all())

except KeyboardInterrupt:
    print("\nTest interrupted.")

finally:
    try:
        if wave is not None and started:
            wave.stop()
    finally:
        manager.disconnect_all()
PY

```





##### Joint Position Control

```bash
```

