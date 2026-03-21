"""
collect_data.py — Generate UR5e IK training dataset using MuJoCo FK.

Samples 100,000 random joint configurations within a tightly constrained
single-branch range, computes end-effector pose via forward kinematics,
and saves to data/ur5e_ik_dataset.npz.

Orientation representation: 6D continuous rotation (first two columns of
the rotation matrix). This avoids Euler angle gimbal lock and wrap-around
discontinuities that degrade neural network learning near singularities.
"""

import numpy as np
import mujoco
from tqdm import tqdm
import os

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_PATH  = "ur5e/ur5e.xml"
OUTPUT_PATH = "data/ur5e_ik_dataset.npz"
N_SAMPLES   = 100_000
SEED        = 42

# Tightly constrained joint limits that select a unique IK solution.
# Each joint restricted to at most π range → eliminates ALL multi-modality.
JOINT_LIMITS = np.array([
    [-np.pi,    np.pi   ],   # shoulder_pan:  full rotation
    [-np.pi,    0.0     ],   # shoulder_lift: [-π, 0]  (elbow-up branch only)
    [ 0.0,      np.pi   ],   # elbow:         [ 0, π]  (positive branch only)
    [-np.pi/2,  np.pi/2 ],   # wrist_1:       [-π/2, π/2] avoids wrap-around ambiguity
    [-np.pi/2,  np.pi/2 ],   # wrist_2:       [-π/2, π/2] removes double wrist solution
    [-np.pi/2,  np.pi/2 ],   # wrist_3:       [-π/2, π/2] avoids wrap-around ambiguity
])


def collect_dataset(model, data, n_samples: int, rng: np.random.Generator):
    """Run FK for n_samples random joint configs; return (joints, pos, rot6d).

    rot6d: first two columns of the 3×3 rotation matrix, flattened to shape (6,).
    This is a singularity-free, continuous orientation representation.
    """
    site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    assert site_id >= 0, "attachment_site not found in model"

    joint_angles = np.zeros((n_samples, 6), dtype=np.float32)
    ee_positions = np.zeros((n_samples, 3), dtype=np.float32)
    ee_rot6d     = np.zeros((n_samples, 6), dtype=np.float32)

    lo = JOINT_LIMITS[:, 0]
    hi = JOINT_LIMITS[:, 1]

    for i in tqdm(range(n_samples), desc="Collecting FK samples"):
        q = rng.uniform(lo, hi).astype(np.float64)

        data.qpos[:6] = q
        mujoco.mj_forward(model, data)

        pos  = data.site_xpos[site_id].copy()
        R    = data.site_xmat[site_id].reshape(3, 3)
        # 6D rotation: first two columns of R, stacked row-wise → [r11,r21,r31, r12,r22,r32]
        rot6d = R[:, :2].T.flatten()

        joint_angles[i] = q.astype(np.float32)
        ee_positions[i] = pos.astype(np.float32)
        ee_rot6d[i]     = rot6d.astype(np.float32)

    return joint_angles, ee_positions, ee_rot6d


def print_summary(joint_angles, ee_positions, ee_rot6d):
    print("\n── Dataset Summary ──────────────────────────────────────────")
    print(f"  joint_angles : {joint_angles.shape}  [{joint_angles.min():.3f}, {joint_angles.max():.3f}]")
    print(f"  ee_positions : {ee_positions.shape}   [{ee_positions.min():.3f}, {ee_positions.max():.3f}]")
    print(f"  ee_rot6d     : {ee_rot6d.shape}  [{ee_rot6d.min():.3f}, {ee_rot6d.max():.3f}]")
    print("\n  Per-joint angle ranges (rad):")
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    for j, name in enumerate(joint_names):
        print(f"    {name:16s}  min={joint_angles[:,j].min():.3f}  max={joint_angles[:,j].max():.3f}")
    print("\n  EE position ranges (m):")
    for ax, label in enumerate(["x", "y", "z"]):
        print(f"    {label}: [{ee_positions[:,ax].min():.3f}, {ee_positions[:,ax].max():.3f}]")
    print("\n  Sample rows (joint_angles | ee_pos | ee_rot6d[:3]):")
    for i in [0, 1, 2]:
        j = joint_angles[i].round(3)
        p = ee_positions[i].round(3)
        r = ee_rot6d[i].round(3)
        print(f"    [{i}]  joints={j}  pos={p}  rot6d={r}")
    print("─────────────────────────────────────────────────────────────\n")


def main():
    os.makedirs("data", exist_ok=True)

    print(f"Loading model: {MODEL_PATH}")
    model = mujoco.MjModel.from_xml_path(MODEL_PATH)
    data  = mujoco.MjData(model)

    rng = np.random.default_rng(SEED)

    joint_angles, ee_positions, ee_rot6d = collect_dataset(model, data, N_SAMPLES, rng)

    print_summary(joint_angles, ee_positions, ee_rot6d)

    np.savez(
        OUTPUT_PATH,
        joint_angles=joint_angles,
        ee_positions=ee_positions,
        ee_rot6d=ee_rot6d,
    )
    print(f"Saved dataset → {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
