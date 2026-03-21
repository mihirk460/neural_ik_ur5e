"""
test.py — Interactive MuJoCo viewer for UR5e neural IK.

The robot continuously tracks the goal marker in real-time. Drag the
goal marker (double-click to select, Ctrl+drag to move) or use keyboard.

Controls:
  Arrow keys   — move goal marker in XY plane
  R / F        — move goal marker Up / Down (Z)
  S            — print detailed status (target vs achieved pose + error)
  W            — save current goal pose as waypoint
  E            — execute all waypoints sequentially
  U            — remove last waypoint
  C            — clear all waypoints
  Q            — quit

IMPORTANT: On macOS, run with:  mjpython test.py
"""

import time
import numpy as np
import mujoco
import mujoco.viewer
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation

# ── Config ────────────────────────────────────────────────────────────────────
MODEL_XML    = "ur5e/ur5e.xml"
WEIGHTS_PATH = "model/ik_net.pth"
SCALER_PATH  = "model/scaler.npz"

MOVE_STEP      = 0.05   # metres per keypress
INTERP_STEPS   = 200    # sim steps for smooth motion (waypoint execution only)
WAYPOINT_PAUSE = 1.0    # seconds to pause at each waypoint
STATUS_INTERVAL = 2.0   # seconds between automatic status prints

HOME_QPOS = np.array([0.0, -1.5, 0.0, -1.5, 0.0, 0.0])
WS_MARGIN = 0.05


# ── Network definition (must match train.py exactly) ─────────────────────────
class IKNet(nn.Module):
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 512),   nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 12),  nn.Tanh(),
        )

    def forward(self, x):
        return self.net(x)


# ── IK model wrapper ──────────────────────────────────────────────────────────
class IKModel:
    def __init__(self, weights_path: str, scaler_path: str):
        scaler = np.load(scaler_path)
        self.X_mean = scaler["X_mean"].astype(np.float32)
        self.X_std  = scaler["X_std"].astype(np.float32)

        self.net = IKNet()
        self.net.load_state_dict(torch.load(weights_path, map_location="cpu"))
        self.net.eval()

    def predict(self, pos: np.ndarray, quat: np.ndarray):
        """pos: (3,) EE position. quat: MuJoCo (w,x,y,z) orientation."""
        # Convert quat → rotation matrix → 6D continuous representation
        r = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
        R = r.as_matrix()
        rot6d = R[:, :2].T.flatten()  # first two columns → shape (6,)

        x = np.concatenate([pos, rot6d]).astype(np.float32)
        x_norm = (x - self.X_mean) / self.X_std

        t0 = time.perf_counter()
        with torch.no_grad():
            sc = self.net(torch.from_numpy(x_norm).unsqueeze(0)).squeeze(0).numpy()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        sins = sc[:6]
        coss = sc[6:]
        joints = np.arctan2(sins, coss)
        return joints, elapsed_ms


# ── Workspace checker ─────────────────────────────────────────────────────────
class WorkspaceChecker:
    def __init__(self, mj_model, mj_data, n_samples: int = 10_000):
        print("Computing workspace bounds (10k FK samples, constrained branch)...")
        site_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")

        # Must match collect_data.py JOINT_LIMITS exactly
        lo = np.array([-np.pi, -np.pi,    0.0,       -np.pi/2, -np.pi/2, -np.pi/2])
        hi = np.array([ np.pi,  0.0,      np.pi,      np.pi/2,  np.pi/2,  np.pi/2])
        rng = np.random.default_rng(0)

        positions = np.zeros((n_samples, 3))
        for i in range(n_samples):
            mj_data.qpos[:6] = rng.uniform(lo, hi)
            mujoco.mj_forward(mj_model, mj_data)
            positions[i] = mj_data.site_xpos[site_id]

        self.pos_min = positions.min(axis=0) - WS_MARGIN
        self.pos_max = positions.max(axis=0) + WS_MARGIN
        print(f"  X: [{self.pos_min[0]:.3f}, {self.pos_max[0]:.3f}]")
        print(f"  Y: [{self.pos_min[1]:.3f}, {self.pos_max[1]:.3f}]")
        print(f"  Z: [{self.pos_min[2]:.3f}, {self.pos_max[2]:.3f}]")

        mj_data.qpos[:6] = HOME_QPOS
        mujoco.mj_forward(mj_model, mj_data)

    def is_reachable(self, pos: np.ndarray) -> bool:
        return np.all(pos >= self.pos_min) and np.all(pos <= self.pos_max)


# ── Waypoint manager ──────────────────────────────────────────────────────────
class WaypointManager:
    def __init__(self):
        self.waypoints = []

    def save(self, pos, quat):
        self.waypoints.append((pos.copy(), quat.copy()))
        print(f"  [Waypoint saved #{len(self.waypoints)}]  pos={pos.round(3)}")

    def undo(self):
        if self.waypoints:
            self.waypoints.pop()
            print(f"  [Waypoint removed]  remaining: {len(self.waypoints)}")
        else:
            print("  [No waypoints to remove]")

    def clear(self):
        self.waypoints.clear()
        print("  [All waypoints cleared]")

    def __len__(self):
        return len(self.waypoints)


# ── Rotation helpers ──────────────────────────────────────────────────────────
def quat_to_euler_zyx(quat: np.ndarray) -> np.ndarray:
    """MuJoCo quat (w,x,y,z) → Euler ZYX (for status display only)."""
    r = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]])
    return r.as_euler("ZYX", degrees=False)


def mat_to_euler_zyx(xmat: np.ndarray) -> np.ndarray:
    """Rotation matrix (3x3 or flat 9) → Euler ZYX (for status display only)."""
    return Rotation.from_matrix(xmat.reshape(3, 3)).as_euler("ZYX", degrees=False)


# ── Status printer ────────────────────────────────────────────────────────────
def print_status(target_pos, target_euler, actual_pos, actual_euler,
                 joints, t_ms, n_waypoints):
    """Print target vs achieved pose and error."""
    pos_err = np.linalg.norm(target_pos - actual_pos)
    orient_diff = np.arctan2(np.sin(target_euler - actual_euler),
                             np.cos(target_euler - actual_euler))
    orient_err = np.linalg.norm(orient_diff)

    print(f"\n{'─'*65}")
    print(f"  Target:   pos=[{target_pos[0]:+.3f}, {target_pos[1]:+.3f}, {target_pos[2]:+.3f}]"
          f"  euler=[{target_euler[0]:+.2f}, {target_euler[1]:+.2f}, {target_euler[2]:+.2f}]")
    print(f"  Achieved: pos=[{actual_pos[0]:+.3f}, {actual_pos[1]:+.3f}, {actual_pos[2]:+.3f}]"
          f"  euler=[{actual_euler[0]:+.2f}, {actual_euler[1]:+.2f}, {actual_euler[2]:+.2f}]")
    print(f"  Error:    position = {pos_err*100:.1f} cm   orientation = {np.degrees(orient_err):.1f}°")
    print(f"  Inference: {t_ms:.3f} ms   Joints: {joints.round(3).tolist()}")
    print(f"  Waypoints saved: {n_waypoints}")
    print(f"{'─'*65}")


# ── Simulation helpers ────────────────────────────────────────────────────────
def move_robot_to(mj_model, mj_data, viewer, target_joints: np.ndarray,
                  steps: int = INTERP_STEPS):
    start = mj_data.qpos[:6].copy()
    for k in range(steps):
        alpha = (k + 1) / steps
        mj_data.ctrl[:6] = start + alpha * (target_joints - start)
        mujoco.mj_step(mj_model, mj_data)
        if k % 5 == 0:
            viewer.sync()


def pause_simulation(mj_model, mj_data, viewer, seconds: float):
    n = int(seconds / mj_model.opt.timestep)
    for k in range(n):
        mujoco.mj_step(mj_model, mj_data)
        if k % 10 == 0:
            viewer.sync()


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    print("Loading MuJoCo model...")
    mj_model = mujoco.MjModel.from_xml_path(MODEL_XML)
    mj_data  = mujoco.MjData(mj_model)

    site_id      = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")
    goal_geom_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, "goal_sphere")
    key_id       = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_KEY,  "home")
    assert site_id >= 0 and goal_geom_id >= 0 and key_id >= 0

    mujoco.mj_resetDataKeyframe(mj_model, mj_data, key_id)
    mj_data.ctrl[:6] = HOME_QPOS.copy()
    mujoco.mj_forward(mj_model, mj_data)

    print("Loading neural IK model...")
    ik_model = IKModel(WEIGHTS_PATH, SCALER_PATH)

    ws = WorkspaceChecker(mj_model, mj_data)

    mujoco.mj_resetDataKeyframe(mj_model, mj_data, key_id)
    mj_data.ctrl[:6] = HOME_QPOS.copy()
    mujoco.mj_forward(mj_model, mj_data)

    wp = WaypointManager()

    mj_data.mocap_pos[0]  = np.array([0.5, 0.0, 0.5])
    mj_data.mocap_quat[0] = np.array([1.0, 0.0, 0.0, 0.0])

    state = {
        "print_status": False, "save_wp": False, "execute": False,
        "undo": False,  "clear": False,   "quit": False,
        "dx": 0.0, "dy": 0.0, "dz": 0.0,
    }

    def on_key(key):
        import glfw
        k = {
            glfw.KEY_S: "print_status",  glfw.KEY_W: "save_wp",
            glfw.KEY_E: "execute",       glfw.KEY_U: "undo",
            glfw.KEY_C: "clear",         glfw.KEY_Q: "quit",
        }.get(key)
        if k:
            state[k] = True
            return
        step = MOVE_STEP
        if key == glfw.KEY_RIGHT: state["dx"] = +step
        if key == glfw.KEY_LEFT:  state["dx"] = -step
        if key == glfw.KEY_UP:    state["dy"] = +step
        if key == glfw.KEY_DOWN:  state["dy"] = -step
        if key == glfw.KEY_R:     state["dz"] = +step
        if key == glfw.KEY_F:     state["dz"] = -step

    print("\n" + "="*65)
    print("UR5e Neural IK — Interactive Viewer (continuous tracking)")
    print("  Robot dynamically follows the goal marker in real-time.")
    print("  Drag goal marker: double-click it, then Ctrl+right-drag")
    print("  Arrow keys : move goal XY  |  R/F : Up/Down")
    print("  S: Print status (target vs achieved)")
    print("  W: Save waypoint  |  E: Execute  |  U: Undo  |  C: Clear")
    print("  Q: Quit")
    print("="*65 + "\n")

    with mujoco.viewer.launch_passive(mj_model, mj_data, key_callback=on_key) as viewer:
        # Enable joint/body reference frame visualization
        viewer.opt.frame = 1   # mjtFrame.mjFRAME_BODY — shows frames on every body

        # Hold home pose for 2 seconds
        print("Holding home position for 2 seconds...")
        t_start = time.time()
        while viewer.is_running() and (time.time() - t_start) < 2.0:
            mujoco.mj_step(mj_model, mj_data)
            viewer.sync()

        last_status = time.time()
        last_joints = HOME_QPOS.copy()
        last_t_ms   = 0.0
        tracking    = True  # continuous tracking mode

        while viewer.is_running():

            # ── Goal marker translation from keypresses ──
            dp = np.array([state["dx"], state["dy"], state["dz"]])
            if np.any(dp != 0):
                mj_data.mocap_pos[0] += dp
                state["dx"] = state["dy"] = state["dz"] = 0.0

            # ── Workspace colour feedback ──
            goal_pos  = mj_data.mocap_pos[0].copy()
            reachable = ws.is_reachable(goal_pos)
            mj_model.geom_rgba[goal_geom_id] = (
                [0.0, 1.0, 0.0, 0.4] if reachable else [1.0, 0.0, 0.0, 0.4]
            )

            # ── Continuous tracking: run inference every frame and update ctrl ──
            if tracking and reachable:
                pos  = mj_data.mocap_pos[0].copy()
                quat = mj_data.mocap_quat[0].copy()
                joints, t_ms = ik_model.predict(pos, quat)
                mj_data.ctrl[:6] = joints
                last_joints = joints
                last_t_ms   = t_ms

            # ── Print status on S or periodically ──
            now = time.time()
            if state["print_status"] or (now - last_status > STATUS_INTERVAL):
                state["print_status"] = False
                last_status = now

                target_pos   = mj_data.mocap_pos[0].copy()
                target_euler = quat_to_euler_zyx(mj_data.mocap_quat[0])
                actual_pos   = mj_data.site_xpos[site_id].copy()
                actual_euler = mat_to_euler_zyx(mj_data.site_xmat[site_id])

                print_status(target_pos, target_euler, actual_pos, actual_euler,
                             last_joints, last_t_ms, len(wp))

            # ── Waypoint / other commands ──

            if state["undo"]:
                state["undo"] = False
                wp.undo()

            if state["clear"]:
                state["clear"] = False
                wp.clear()

            if state["save_wp"]:
                state["save_wp"] = False
                wp.save(mj_data.mocap_pos[0], mj_data.mocap_quat[0])

            if state["execute"]:
                state["execute"] = False
                if len(wp) == 0:
                    print("  [No waypoints — press W to save some first]")
                else:
                    n = len(wp)
                    print(f"\n── Executing {n} waypoints ──")
                    tracking = False  # pause continuous tracking during waypoint execution
                    for i, (wpos, wquat) in enumerate(wp.waypoints):
                        mj_data.mocap_pos[0]  = wpos
                        mj_data.mocap_quat[0] = wquat
                        if ws.is_reachable(wpos):
                            joints, t_ms = ik_model.predict(wpos, wquat)
                            print(f"  [{i+1}/{n}] inference={t_ms:.2f}ms  pos={wpos.round(3)}")
                            move_robot_to(mj_model, mj_data, viewer, joints)
                        else:
                            print(f"  [{i+1}/{n}] Skipped — outside workspace")
                        pause_simulation(mj_model, mj_data, viewer, WAYPOINT_PAUSE)
                    print("── Sequence complete — resuming continuous tracking ──\n")
                    tracking = True

            if state["quit"]:
                print("Quitting...")
                break

            mujoco.mj_step(mj_model, mj_data)
            viewer.sync()


if __name__ == "__main__":
    main()
