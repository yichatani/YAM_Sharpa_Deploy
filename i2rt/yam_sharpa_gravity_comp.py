import argparse
import time
import logging
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from i2rt.robots.get_robot import get_yam_robot
from i2rt.robots.motor_chain_robot import compute_virtual_wall_torque
from i2rt.robots.utils import (
    ArmType,
    GripperType,
    combine_arm_and_gripper_xml,
)
from i2rt.utils.mujoco_utils import MuJoCoKDL


# ============================================================
# Configuration
# ============================================================

URDF_PATH = "right_sharpa_wave_with_flange.urdf"

ADAPTER_THICKNESS = 0.030  # m
ADAPTER_RADIUS = 0.030     # m, approximate

# Rotation of Sharpa relative to the YAM mount frame
# Modify if the actual mounting orientation is different.
MOUNT_RPY_DEG = [0.0, 0.0, 0.0]

np.set_printoptions(precision=6, suppress=True)


# ============================================================
# URDF utilities
# ============================================================

def parse_vector(text):
    return np.fromstring(text, sep=" ")


def origin_to_transform(origin):
    T = np.eye(4)

    if origin is None:
        return T

    xyz = parse_vector(origin.get("xyz", "0 0 0"))
    rpy = parse_vector(origin.get("rpy", "0 0 0"))

    T[:3, :3] = Rotation.from_euler(
        "xyz", rpy
    ).as_matrix()

    T[:3, 3] = xyz

    return T


def parallel_axis(mass, displacement):
    """
    Parallel-axis theorem.

    Returns the inertia shift for a displacement
    between two reference points.
    """
    d = np.asarray(displacement)

    return mass * (
        np.dot(d, d) * np.eye(3)
        - np.outer(d, d)
    )


# ============================================================
# Calculate equivalent rigid-body inertia of Sharpa
# ============================================================

def compute_hand_inertia(urdf_path):

    root = ET.parse(urdf_path).getroot()

    links = {
        link.get("name"): link
        for link in root.findall("link")
    }

    joints = root.findall("joint")

    child_links = {
        joint.find("child").get("link")
        for joint in joints
    }

    root_links = set(links) - child_links

    if len(root_links) != 1:
        raise RuntimeError(
            f"Unexpected URDF roots: {root_links}"
        )

    base_link = root_links.pop()

    # All hand joints are assumed to be at zero position.
    transforms = {
        base_link: np.eye(4)
    }

    pending = list(joints)

    while pending:
        remaining = []

        for joint in pending:

            parent = joint.find("parent").get("link")
            child = joint.find("child").get("link")

            if parent not in transforms:
                remaining.append(joint)
                continue

            T_parent_child = origin_to_transform(
                joint.find("origin")
            )

            transforms[child] = (
                transforms[parent] @ T_parent_child
            )

        if len(remaining) == len(pending):
            raise RuntimeError(
                "Failed to resolve URDF transforms."
            )

        pending = remaining

    masses = []
    centers = []
    inertias = []

    for name, link in links.items():

        inertial = link.find("inertial")

        if inertial is None:
            continue

        mass = float(
            inertial.find("mass").get("value")
        )

        if mass <= 0:
            continue

        T_link_inertial = origin_to_transform(
            inertial.find("origin")
        )

        T = transforms[name] @ T_link_inertial

        com = T[:3, 3]
        R = T[:3, :3]

        inertia = inertial.find("inertia")

        ixx = float(inertia.get("ixx"))
        ixy = float(inertia.get("ixy"))
        ixz = float(inertia.get("ixz"))
        iyy = float(inertia.get("iyy"))
        iyz = float(inertia.get("iyz"))
        izz = float(inertia.get("izz"))

        I_local = np.array([
            [ixx, ixy, ixz],
            [ixy, iyy, iyz],
            [ixz, iyz, izz],
        ])

        I_base = R @ I_local @ R.T

        masses.append(mass)
        centers.append(com)
        inertias.append(I_base)

    masses = np.asarray(masses)
    centers = np.asarray(centers)

    total_mass = np.sum(masses)

    total_com = np.sum(
        masses[:, None] * centers,
        axis=0
    ) / total_mass

    total_inertia = np.zeros((3, 3))

    for mass, com, inertia in zip(
        masses, centers, inertias
    ):
        total_inertia += (
            inertia
            + parallel_axis(
                mass,
                com - total_com
            )
        )

    return total_mass, total_com, total_inertia


# ============================================================
# Combine Sharpa and 3D-printed adapter
# ============================================================

def compute_payload(adapter_mass):

    if not np.isfinite(adapter_mass) or adapter_mass < 0:
        raise ValueError("Invalid adapter mass.")

    hand_mass, hand_com, hand_inertia = (
        compute_hand_inertia(URDF_PATH)
    )

    print("\n========== Sharpa Hand ==========")
    print("Mass:", hand_mass, "kg")
    print("CoM:", hand_com, "m")
    print("Inertia:\n", hand_inertia)

    # Transform Sharpa into the YAM mount frame
    R_mount = Rotation.from_euler(
        "xyz",
        MOUNT_RPY_DEG,
        degrees=True
    ).as_matrix()

    mount_translation = np.array([
        0.0,
        0.0,
        ADAPTER_THICKNESS
    ])

    hand_com = (
        R_mount @ hand_com
        + mount_translation
    )

    hand_inertia = (
        R_mount @ hand_inertia @ R_mount.T
    )

    # Approximate the adapter as a uniform cylinder.
    adapter_com = np.array([
        0.0,
        0.0,
        ADAPTER_THICKNESS / 2
    ])

    r = ADAPTER_RADIUS
    h = ADAPTER_THICKNESS

    Ixx = adapter_mass * (
        3 * r**2 + h**2
    ) / 12

    Iyy = Ixx
    Izz = adapter_mass * r**2 / 2

    adapter_inertia = np.diag([
        Ixx, Iyy, Izz
    ])

    # Combine mass and center of mass
    total_mass = hand_mass + adapter_mass

    total_com = (
        hand_mass * hand_com
        + adapter_mass * adapter_com
    ) / total_mass

    # Combine inertia at the new center of mass
    total_inertia = (
        hand_inertia
        + parallel_axis(
            hand_mass,
            hand_com - total_com
        )
        + adapter_inertia
        + parallel_axis(
            adapter_mass,
            adapter_com - total_com
        )
    )

    # Convert full inertia tensor into principal inertia
    # and inertial-frame quaternion.
    principal_inertia, R_inertia = np.linalg.eigh(
        total_inertia
    )

    # Ensure a proper right-handed rotation matrix
    if np.linalg.det(R_inertia) < 0:
        R_inertia[:, -1] *= -1

    if np.any(principal_inertia <= 0):
        raise RuntimeError("Invalid principal inertia.")

    if (
        principal_inertia[-1]
        > principal_inertia[0] + principal_inertia[1]
    ):
        raise RuntimeError("Invalid inertia triangle inequality.")

    # scipy quaternion: xyzw
    quat_xyzw = Rotation.from_matrix(
        R_inertia
    ).as_quat()

    # MuJoCo quaternion: wxyz
    quat_wxyz = quat_xyzw[[3, 0, 1, 2]]

    ee_inertia = np.concatenate([
        total_com,
        quat_wxyz,
        principal_inertia
    ])

    print("\n========== Combined Payload ==========")
    print("Adapter mass:", adapter_mass, "kg")
    print("Total mass:", total_mass, "kg")
    print("CoM:", total_com, "m")
    print("Quaternion (wxyz):", quat_wxyz)
    print("Principal inertia:", principal_inertia)
    print("ee_inertia:", ee_inertia)

    return float(total_mass), ee_inertia


# ============================================================
# Offline gravity torque verification
# ============================================================

def verify_model(ee_mass, ee_inertia):

    # Original YAM model without payload
    original_xml = combine_arm_and_gripper_xml(
        ArmType.YAM,
        GripperType.NO_GRIPPER
    )

    # YAM model with Sharpa payload
    payload_xml = combine_arm_and_gripper_xml(
        ArmType.YAM,
        GripperType.NO_GRIPPER,
        ee_mass=ee_mass,
        ee_inertia=ee_inertia
    )

    original_kdl = MuJoCoKDL(original_xml)
    payload_kdl = MuJoCoKDL(payload_xml)

    # Representative test configurations.
    # These are used only for offline computation.
    test_poses = [
        np.array([0, 0, 0, 0, 0, 0], dtype=float),
        np.array([0, 0.5, 0.5, 0, 0, 0]),
        np.array([0, 1.0, 0.5, 0, 0.3, 0]),
    ]

    gravity_factor = np.array([
        1.0, 1.1, 1.1, 1.2, 1.0, 1.0
    ])

    # Motor encoding limits from your startup logs.
    # These are not continuous torque ratings.
    motor_tmax = np.array([
        28, 28, 28, 10, 10, 10
    ])

    print("\n========== Offline Gravity Test ==========")

    for q in test_poses:

        zeros = np.zeros_like(q)

        g_original = original_kdl.compute_inverse_dynamics(
            q, zeros, zeros
        )

        g_payload = payload_kdl.compute_inverse_dynamics(
            q, zeros, zeros
        )

        g_command = gravity_factor * g_payload

        print("\nJoint position:", q)
        print("Original gravity:", g_original)
        print("With payload:", g_payload)
        print("Additional torque:", g_payload - g_original)
        print("Scaled gravity torque:", g_command)

        if not np.all(np.isfinite(g_payload)):
            raise RuntimeError("Non-finite gravity torque.")

        if np.max(np.abs(g_payload)) > 25:
            raise RuntimeError(
                "Gravity torque exceeds SDK safety threshold."
            )

        if np.any(np.abs(g_command) >= motor_tmax):
            raise RuntimeError(
                "Gravity command reaches motor encoding limit."
            )

    print("\nOffline model checks passed.")


# ============================================================
# Real robot gravity compensation
# ============================================================

def verify_wall(ee_mass, ee_inertia, wall):
    """Numerical checks only; no hardware commands."""
    if wall is None:
        return
    margin, kp, kd, cap = wall
    xml = combine_arm_and_gripper_xml(
        ArmType.YAM, GripperType.NO_GRIPPER,
        ee_mass=ee_mass, ee_inertia=ee_inertia,
    )
    kdl = MuJoCoKDL(xml)
    lower, upper = map(float, kdl.joint_limits[5])
    print("\n========== Offline J6 Virtual Wall Test ==========")
    print("J6 limits (deg):", np.degrees([lower, upper]))
    print("Wall activation (deg):", np.degrees([lower + margin, upper - margin]))
    mid = (lower + upper) / 2
    def torque(q, dq):
        return compute_virtual_wall_torque(
            q, dq, lower, upper, margin, kp, kd, cap
        )
    assert torque(mid, 0.0) == 0.0
    assert torque(lower, -0.5) >= torque(lower, 0.5) > 0.0
    assert torque(upper, 0.5) <= torque(upper, -0.5) < 0.0
    for q6 in np.linspace(lower, upper, 13):
        q = np.array([0, 0.5, 0.5, 0, 0, q6], dtype=float)
        z = np.zeros_like(q)
        g = kdl.compute_inverse_dynamics(q, z, z)
        if not np.all(np.isfinite(g)) or np.max(np.abs(g)) > 25:
            raise RuntimeError("Gravity model failed wall pose check.")
        for dq6 in (-0.5, 0.0, 0.5):
            extra = torque(q6, dq6)
            assert abs(extra) <= cap + 1e-12
            total = g * np.array([1., 1.1, 1.1, 1.2, 1., 1.])
            total[5] += extra
            if np.any(np.abs(total) >= np.array([28, 28, 28, 10, 10, 10])):
                raise RuntimeError("Sampled feedforward reaches encoding limit.")
        print(f"J6={np.degrees(q6):7.2f} deg; "
              f"wall torque at rest={torque(q6, 0):+.4f} Nm")
    print("Numerical wall checks passed (not a hardware safety validation).")


def run_robot(ee_mass, ee_inertia, channel, wall):

    print("\nWARNING: REAL ROBOT CONTROL")
    print("Motors will be enabled.")
    print("Gravity compensation is not position holding.")
    print("Provide physical support before starting and stopping.")
    print("Keep the arm supported throughout experimental testing.")
    print("The OEM hard limit can still stop the entire arm.")
    if wall is not None:
        print("Experimental wall parameters:", wall)
        print("Wall is enabled only AFTER SDK initialization.")
        print("Use only independently validated gains.")
    else:
        print("Virtual wall disabled.")

    confirmation = input(
        "Type START to enable the robot: "
    )

    if confirmation != "START":
        print("Cancelled.")
        return

    robot = None

    try:

        robot = get_yam_robot(
            channel=channel,
            arm_type=ArmType.YAM,
            gripper_type=GripperType.NO_GRIPPER,

            ee_mass=ee_mass,
            ee_inertia=ee_inertia,

            zero_gravity_mode=True,
            control_mode="pd",

            enable_auto_recovery=False,
            use_coulomb_friction=False,

            sim=False
        )

        if wall is not None:
            margin, kp, kd, cap = wall
            robot.configure_soft_joint_limit(5, margin, kp, kd, cap)

        print("\nGravity compensation started.")
        print("Support the arm before pressing Ctrl+C.")

        next_print = 0.0
        while True:
            if not robot.motor_chain.running or not robot._server_thread.is_alive():
                raise RuntimeError(
                    "Control loop stopped: gravity compensation may be lost. "
                    "Keep the arm physically supported."
                )

            now = time.monotonic()
            if now >= next_print:
                obs = robot.get_observations()
                q = obs["joint_pos"]
                dq = obs["joint_vel"]
                tau = robot.get_motor_torques()

                print("\nJoint position (deg):", np.round(np.degrees(q), 2))
                print("Joint velocity (rad/s):", np.round(dq, 3))
                if tau is not None:
                    print("Feedforward torque (Nm):", np.round(tau, 3))
                if wall is not None:
                    lower, upper = robot.get_robot_info()["joint_limits"][5]
                    margin = wall[0]
                    if q[5] <= lower + margin or q[5] >= upper - margin:
                        print("J6 near limit: return toward the center of travel.")
                next_print = now + 1.0

            time.sleep(0.05)

    except KeyboardInterrupt:
        print("\nStopping gravity compensation.")

    finally:

        if robot is not None:
            robot.close()

        print("Robot program exited.")


# ============================================================
# Main
# ============================================================

def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--adapter-mass",
        type=float,
        default=None,
        help="Measured adapter mass in kg."
    )

    parser.add_argument(
        "--channel",
        type=str,
        default="can0"
    )

    parser.add_argument(
        "--real",
        action="store_true",
        help="Enable real robot control."
    )

    parser.add_argument("--wall-margin-deg", type=float, default=20.0)
    parser.add_argument("--wall-kp", type=float, default=None)
    parser.add_argument("--wall-kd", type=float, default=None)
    parser.add_argument("--wall-max-torque", type=float, default=None)
    parser.add_argument("--no-wall", action="store_true",
                        help="Use original gravity compensation without the experimental wall.")

    args = parser.parse_args()
    supplied = (args.wall_kp, args.wall_kd, args.wall_max_torque)
    if args.no_wall:
        if any(v is not None for v in supplied):
            parser.error("--no-wall conflicts with wall gains.")
        wall = None
    else:
        if all(v is None for v in supplied) and not args.real:
            supplied = (3.0, 0.3, 0.8)
            print("Using illustrative wall gains for offline checks only.")
        if any(v is None for v in supplied):
            parser.error("Specify all three validated wall gains, or --no-wall.")
        wall = (np.deg2rad(args.wall_margin_deg), *supplied)
        if not np.all(np.isfinite(wall)):
            parser.error("Wall parameters must be finite.")

    logging.basicConfig(level=logging.INFO)

    if args.real and args.adapter_mass is None:
        parser.error(
            "Real robot mode requires a measured "
            "--adapter-mass value."
        )

    adapter_mass = args.adapter_mass

    if adapter_mass is None:
        adapter_mass = 0.08

        print(
            "Using estimated 80 g adapter mass "
            "for offline verification only."
        )

    ee_mass, ee_inertia = compute_payload(
        adapter_mass
    )

    verify_model(
        ee_mass,
        ee_inertia
    )

    verify_wall(ee_mass, ee_inertia, wall)

    if args.real:
        run_robot(
            ee_mass,
            ee_inertia,
            args.channel,
            wall,
        )

    else:
        print("\nOffline mode finished.")
        print("No CAN commands were sent.")


if __name__ == "__main__":
    main()