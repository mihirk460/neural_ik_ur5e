# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**Neural Inverse Kinematics Solver for UR5e in MuJoCo**

The goal is to train a neural network to learn inverse kinematics (IK) for a UR5e robot arm (6 DOF) in MuJoCo simulation. The primary objective is to compare inference speed of a trained neural network against traditional analytical IK solvers.

**Key Reference:** See `DL_project_objectives.txt` for detailed project specifications, constraints, and success criteria.

## Repository Structure

```
.
├── DL_project_objectives.txt    # Complete project specification
├── collect_data.py              # Script to generate and save training dataset
├── train.py                     # Script to train neural IK model
├── test.py                      # Script to run interactive inference on trained model
├── ur5e/                         # UR5e robot model and assets
│   ├── ur5e.xml                 # MuJoCo model definition (6 DOF)
│   └── assets/                  # 3D mesh files (.obj) for visualization
├── data/                         # Stores collected training datasets
│   └── [to be populated by collect_data.py]
└── model/                        # Stores trained PyTorch model weights
    └── [to be populated by train.py]
```

## Development Workflow & Key Scripts

### 1. Data Collection (`collect_data.py`)
**Purpose:** Generate 20,000+ (joint angles → Cartesian pose) mappings

- Load UR5e model from `ur5e/ur5e.xml` using MuJoCo
- Sample random joint configurations within valid ranges
- Use MuJoCo forward kinematics to compute end-effector pose
- Save dataset to `data/` (as `.npz` or `.pkl` format)
- Output format: (N, 6) joint angles + (N, 6) Cartesian pose (3D position + 3D orientation)
- Dataset should be split/saved in a way that allows train/val/test splits

### 2. Model Training (`train.py`)
**Purpose:** Train PyTorch MLP to map 6D Cartesian poses → 6D joint angles

- Load dataset from `data/`
- Architecture: 3-4 hidden layers, 256-512 units, ReLU activation
- Input: 6D Cartesian pose (end-effector position + orientation)
- Output: 6D joint angles
- Loss: MSE between predicted and ground-truth joint angles
- Hyperparameters: batch_size=32-64, lr=0.001, epochs=50-100, train/val=80/20
- Save trained model weights to `model/`

### 3. Interactive Inference & Waypoint Execution (`test.py`)
**Purpose:** Visual interface to set target poses and execute trajectories through waypoints

#### Core Features:
- **Visual Goal Marker:** Display an interactive goal object (e.g., transparent sphere or frame) in MuJoCo viewport
  - Represents target end-effector pose
  - User can drag/position using mouse to set desired pose

- **Workspace Validation:** Real-time validation as user moves goal marker
  - Check if goal is within UR5e workspace bounds
  - Visual feedback (color change or warning) for unreachable poses

- **Single Target Execution:**
  - Once goal marker is positioned (valid pose), press **S** to run inference
  - Neural network predicts joint angles for target pose
  - Robot arm smoothly moves to target position (position control)
  - Display predicted joint angles and inference time

#### Waypoint Recording & Playback:
- **Save Current Pose:** Press **W** to save current goal marker pose as a waypoint
  - Stores: (position, orientation, timestamp)
  - Display list of saved waypoints with indices

- **Execute Waypoint Sequence:** Press **E** to start execution
  - Robot visits each saved waypoint sequentially
  - 1 second pause at each waypoint before moving to next
  - Smooth interpolation between poses (optional: use position control)
  - Display current waypoint index and progress

- **Waypoint Management:**
  - Clear last waypoint: Press **U** (undo)
  - Clear all waypoints: Press **C**
  - Display waypoints visually (optional: render waypoint markers or trajectory)

#### Simulation Lifecycle:
- **Persistent Viewer:** Use `mujoco.viewer.launch_passive()` for interactive window
- **No Auto-Close:** Simulation window remains open after waypoint execution completes
- **User Controls:** Window stays open for additional pose adjustments or new waypoint sequences
- **Clean Exit:** Press **Q** or close window to exit gracefully

#### Technical Approach:
- **Goal Marker Implementation:**
  - Create a visual-only body in MuJoCo (zero mass, free joint)
  - Update position/orientation based on mouse input from viewer
  - Query goal marker pose (xpos, xmat) at each timestep for inference

- **Mouse Interaction:**
  - Leverage MuJoCo viewer's built-in mouse controls or implement custom callback
  - Detect mouse movement/drag and update goal marker position
  - Convert screen coordinates to world coordinates using MuJoCo rendering tools

- **Inference Timing:**
  - Run inference asynchronously or on-demand to avoid blocking visualization
  - Update robot control targets each timestep with predicted joint angles

- **Rendering & Feedback:**
  - Optional: Render predicted trajectory (path from current EE to target)
  - Show inference time, joint errors, or distance-to-target in viewer overlay

## Technical Architecture Notes

### Robot Model (UR5e)
- **DOF:** 6 (all revolute joints)
- **Joint ranges:** Defined in `ur5e.xml` (some joints have ±π limit, others ±2π)
- **Control interface:** MuJoCo provides FK computation and physics simulation
- **IK challenge:** Non-redundant manipulator (6 DOF with 6 EE DOF), but still has singularities near workspace boundaries

### Neural Network Design
- **Input:** 6D Cartesian (3D position [m] + 3D orientation as Euler angles or quaternion)
  - Consider normalization: position ≈ [-2, 2]m range, orientation ≈ [-π, π]
- **Output:** 6D joint angles in radians
- **Key consideration:** Multiple IK solutions may exist (kinematic redundancy in some poses)
  - Training on random samples will implicitly learn one mode; may struggle on complex manifolds
- **Expected generalization:** Network should perform well on interpolated poses but may struggle at workspace boundaries

### Data Collection Notes
- Random sampling in joint space → uniform coverage of reachable workspace
- Cartesian target poses should be validated to ensure reachability
- Include joint limits in sampling: some UR5e joints have ±π limits (shoulder lift, etc.)

### Robot Control & Home Position
- **Control Mode:** Position control (not force/torque control)
  - MuJoCo position controller: Use `general` actuators in XML with position targets
  - Set joint damping to avoid oscillation around target position
- **Home Position:** Vertical/erect configuration
  - All joints at 0 radians (or a configuration with arm pointing straight up)
  - This should be the starting pose for any visualization or interactive tests
  - Used as reference for workspace validation in `test.py`

## Dependencies & Setup

Expected Python packages:
- `mujoco` (or `dm-control` wrapper) - physics simulation
- `torch` - neural network training
- `numpy`, `scipy` - data processing and traditional IK solver
- `matplotlib` - visualization and plots

Setup script (to be created):
```bash
pip install mujoco torch numpy scipy matplotlib
```

## Testing & Evaluation

### Key Metrics
1. **Data collection:** Dataset size, coverage (check distribution of poses)
2. **Training:** Loss convergence, validation accuracy
3. **Inference speed:** ms per prediction on M1 CPU
4. **Solver comparison:** Time ratio (IK solver / neural network)
5. **Accuracy:** Joint angle RMSE on test set

### test.py Interactive Controls
**Keyboard Shortcuts:**
- **S** - Submit/Solve: Run inference on current goal marker pose, move robot to target
- **W** - Save Waypoint: Record current goal marker pose as waypoint
- **E** - Execute: Run robot through all saved waypoints sequentially (1 sec pause at each)
- **U** - Undo: Remove last saved waypoint
- **C** - Clear: Remove all waypoints
- **Q** - Quit: Close simulation and exit

**Mouse Controls:**
- **Left-click + Drag** on goal marker to reposition target pose in 3D
- Goal marker provides visual feedback (color/transparency) based on reachability
- Real-time workspace validation as marker moves

**Visual Output:**
- Current goal marker pose (position + orientation)
- Predicted joint angles after inference
- Inference time and error metrics
- List of saved waypoints with execution progress
- Optional: Trajectory visualization from current EE to target

## Important Implementation Details

### Forward Kinematics in MuJoCo
- Use `mujoco.forward()` after setting joint configuration
- End-effector body: likely named "tool0" or "tcp" (verify in XML)
- Retrieve pose via body xpos (position) and xmat (rotation matrix)

### Orientation Representation
- Decision: Euler angles (yaw-pitch-roll) vs quaternion vs rotation matrix
- Euler angles are intuitive but have gimbal lock issues
- Quaternion is compact (4D) but nonlinear
- **Recommendation:** Train on Euler angles (3D), then optionally refine with quaternion

### Joint Limits & Constraints
- UR5e has asymmetric joint limits defined in `ur5e.xml`
- Enforce during data collection: sample within valid ranges
- Test set should include edge cases (near joint limits)

### MuJoCo Viewer & Interactive Controls (for test.py)
- **Viewer Launch:** Use `mujoco.viewer.launch_passive(model, data)` for non-blocking interactive window
- **Persistent Loop:** Implement custom simulation loop to:
  - Update viewer at each timestep
  - Check keyboard input for user commands
  - Detect mouse position/drag events
  - Update goal marker and robot controls
  - Compute inference asynchronously without blocking render loop

- **Goal Marker in Model:**
  - Add a visual body to `ur5e.xml` (or create dynamically) for goal representation
  - Use free joint (6 DOF) so position/orientation can be set programmatically
  - Render as semi-transparent sphere or coordinate frame for visibility

- **Mouse Interaction:**
  - MuJoCo viewer has limited built-in mouse support; may need:
    - Direct access to viewer's mouse state (if available in API)
    - Or use pygame/other library alongside MuJoCo for mouse input
    - Map screen coordinates to 3D world space using viewport transformation

- **Keyboard Input:**
  - Use `mujoco.viewer` context manager or polling on viewer state
  - Detect key presses (S, W, E, U, C, Q) within simulation loop

- **Visualization Layers:**
  - Robot arm (UR5e model)
  - Goal marker (target end-effector pose)
  - Current end-effector marker (from FK)
  - Waypoint markers (optional: show all saved poses)
  - Optional trajectory visualization (line from current EE to goal)

### Workspace Validation (for test.py)
- **Reachability check:** Given a target Cartesian pose, verify it's within UR5e workspace
- **Strategy:**
  1. Sample multiple random joint configurations
  2. Compute FK for each → establish bounds of reachable workspace (min/max x, y, z, orientation)
  3. Check if target pose falls within these bounds
  4. Optionally: Use IK solver attempt (if successful, pose is reachable)
- **Pose normalization:** Ensure consistent orientation representation (Euler angles recommended)
- **Edge cases:** Poses at workspace boundaries may be valid but difficult for neural network

### Inverse Kinematics Solver Baseline
- Option 1: scipy.optimize.minimize with FK as constraint
- Option 2: MuJoCo's native IK solver (if available)
- Option 3: Numerical IK using Jacobian (for comparison)

## Previous Related Work

This project builds on a successful neural IK solver for KUKA IIWA (7 DOF) in PyBullet:
- Repository: https://github.com/mihirk460/neural_ik_solver
- Key lessons: Learned model showed 10-100x speedup over analytical solver with acceptable accuracy

## Common Debugging

**Interactive Viewer Issues:**
- Mouse input not working: Verify pygame or mouse library is available; test mouse event polling
- Goal marker not moving: Check if mouse coordinates are correctly transformed to world space
- Simulation lag during inference: Run inference in separate thread to avoid blocking render loop
- Keyboard input not detected: Verify viewer context manager supports key input callbacks

**Data Mismatch:** If training loss doesn't decrease
- Check dataset distribution: plot joint angles and Cartesian poses
- Verify FK computation is correct by manually inspecting a few samples
- Ensure input/output normalization is consistent

**Poor Generalization:** If test accuracy is much worse than validation
- Network may be overfitting; add dropout or L2 regularization
- Increase dataset size or augment with synthetic samples
- Check for outliers in test set (singularities or workspace boundaries)

**Inference Speed Not Improved:** If neural network is slower than expected
- Profile with `torch.profiler` to identify bottlenecks
- Ensure MuJoCo solver isn't being called in background
- Verify model is in eval mode and no gradients are computed

