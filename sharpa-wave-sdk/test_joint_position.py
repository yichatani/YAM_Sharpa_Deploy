import sys
import time
import numpy as np

sys.path.insert(0, "/opt/sharpa-wave-sdk/python")

from sharpa import (
    SharpaWaveManager,
    SharpaWaveConfig,
    ControlMode,
    ControlSource,
)

SN = "WAVESEB1R-000079"

JOINT_ID = 7
DELTA_DEG = 5.0
CONTROL_HZ = 50
DT = 1.0 / CONTROL_HZ

manager = SharpaWaveManager.get_instance()

wave = None
started = False
control_attempted = False

old_speed = None
old_current = None


def check(err, name):
    if err.code != 0:
        raise RuntimeError(
            f"{name}: code={err.code}, "
            f"message={err.message}"
        )


def get_q():
    q = np.asarray(
        wave.get_states().angles,
        dtype=np.float64
    ).copy()

    if q.shape != (22,) or not np.isfinite(q).all():
        raise RuntimeError("Invalid joint state")

    return q


def execute_segment(q_start, q_end, duration):
    steps = max(1, int(duration * CONTROL_HZ))
    t_start = time.monotonic()

    for i in range(steps + 1):
        alpha = i / steps

        q_target = (
            (1.0 - alpha) * q_start
            + alpha * q_end
        )

        err = wave.set_joint_position(q_target.tolist())
        check(err, "set_joint_position")

        q_actual = get_q()

        tracking_error = np.rad2deg(q_target - q_actual)

        if np.max(np.abs(tracking_error)) > 8.0:
            raise RuntimeError(
                "Excessive tracking error. Aborting."
            )

        if i % 10 == 0 or i == steps:
            print(
                f"Target: "
                f"{np.rad2deg(q_target[JOINT_ID]):7.3f} deg | "
                f"Actual: "
                f"{np.rad2deg(q_actual[JOINT_ID]):7.3f} deg | "
                f"Error: "
                f"{tracking_error[JOINT_ID]:7.3f} deg",
                flush=True
            )

        deadline = t_start + (i + 1) * DT
        time.sleep(max(0.0, deadline - time.monotonic()))


try:
    time.sleep(2)

    sns = manager.get_all_device_sn()

    if SN not in sns:
        raise RuntimeError("Expected hand not found")

    config = SharpaWaveConfig()
    config.disable_tactile = True

    wave = manager.connect(SN, config)

    started = wave.start()

    if not started:
        raise RuntimeError("Failed to start")

    deadline = time.monotonic() + 10

    while not wave.is_hand_ready():
        if time.monotonic() > deadline:
            raise TimeoutError("Hand not ready")
        time.sleep(0.1)

    print("\nHand ready!")

    q_initial = get_q()

    print("\nInitial joint positions (deg):")
    print(np.round(np.rad2deg(q_initial), 3))

    q_goal = q_initial.copy()
    q_goal[JOINT_ID] += np.deg2rad(DELTA_DEG)

    if not (
        0.0 <= np.rad2deg(q_initial[JOINT_ID]) <= 95.0
        and 0.0 <= np.rad2deg(q_goal[JOINT_ID]) <= 95.0
    ):
        raise RuntimeError("Index PIP target outside limits")

    print("\nJoint ID:", JOINT_ID)
    print("Joint name: Index PIP")
    print("Relative motion:", DELTA_DEG, "deg")

    print("\nInitial:", np.rad2deg(q_initial[JOINT_ID]))
    print("Goal:   ", np.rad2deg(q_goal[JOINT_ID]))

    print("\nWARNING: Physical hand will move.")

    answer = input("Type MOVE to start: ")

    if answer != "MOVE":
        raise SystemExit("Cancelled")

    # Save original coefficients.
    err, old_speed = wave.get_speed_coeff()
    check(err, "get_speed_coeff")

    err, old_current = wave.get_current_coeff()
    check(err, "get_current_coeff")

    # Conservative speed/current settings.
    check(
        wave.set_speed_coeff(min(float(old_speed), 0.5)),
        "set_speed_coeff"
    )

    check(
        wave.set_current_coeff(min(float(old_current), 0.5)),
        "set_current_coeff"
    )

    # These calls may automatically enable the hand.
    control_attempted = True

    check(
        wave.set_control_source(ControlSource.SDK),
        "set_control_source"
    )

    check(
        wave.set_control_mode(ControlMode.POSITION),
        "set_control_mode"
    )

    check(
        wave.set_joint_position(q_initial.tolist()),
        "initial position command"
    )

    print("\n===== HOLD INITIAL POSITION =====")
    execute_segment(q_initial, q_initial, 1.0)

    print("\n===== MOVE FORWARD =====")
    execute_segment(q_initial, q_goal, 2.0)

    print("\n===== HOLD TARGET =====")
    execute_segment(q_goal, q_goal, 2.0)

    q_reached = get_q()

    print("\n===== RETURN =====")
    execute_segment(q_goal, q_initial, 2.0)

    print("\n===== HOLD INITIAL POSITION =====")
    execute_segment(q_initial, q_initial, 1.0)

    q_final = get_q()

    print("\n========== TEST SUMMARY ==========")

    print(
        "Requested displacement:",
        DELTA_DEG, "deg"
    )

    print(
        "Actual displacement:",
        np.rad2deg(
            q_reached[JOINT_ID] - q_initial[JOINT_ID]
        ), "deg"
    )

    print(
        "Goal tracking error:",
        np.rad2deg(
            q_goal[JOINT_ID] - q_reached[JOINT_ID]
        ), "deg"
    )

    print(
        "Return error:",
        np.rad2deg(
            q_final[JOINT_ID] - q_initial[JOINT_ID]
        ), "deg"
    )

    other = np.arange(22) != JOINT_ID

    print(
        "Other joints max displacement at goal:",
        np.max(np.abs(np.rad2deg(
            q_reached[other] - q_initial[other]
        ))), "deg"
    )

except KeyboardInterrupt:
    print("\nMotion interrupted by user.")

finally:
    if wave is not None and started:
        try:
            if control_attempted:
                print("\nSwitching to ZERO_FORCE...")
                check(
                    wave.set_control_mode(ControlMode.ZERO_FORCE),
                    "set ZERO_FORCE"
                )

                if old_speed is not None:
                    check(
                        wave.set_speed_coeff(old_speed),
                        "restore speed coefficient"
                    )

                if old_current is not None:
                    check(
                        wave.set_current_coeff(old_current),
                        "restore current coefficient"
                    )

        except Exception as e:
            print("Cleanup error:", e)

        finally:
            try:
                wave.stop()
            finally:
                manager.disconnect_all()
    else:
        manager.disconnect_all()
