"""
train.py — Train a PyTorch MLP for UR5e inverse kinematics.

Input:  9D pose = EE position (3) + 6D continuous rotation (first 2 cols of R)
Output: 12D sin/cos encoding of 6 joint angles
        → reconstruct joints via atan2 during inference

Improvements over baseline:
  - Tighter joint limits in dataset eliminate multi-modality
  - 6D rotation input (vs Euler ZYX) eliminates gimbal-lock discontinuities
  - OneCycleLR for smooth warmup + cosine anneal (no early stopping needed)
  - Small Gaussian noise on inputs during training for regularisation
  - 100k dataset for better coverage

Saves: model/ik_net.pth, model/scaler.npz, model/training_log.csv, model/loss_curve.png
"""

import os
import csv
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Config ────────────────────────────────────────────────────────────────────
DATA_PATH    = "data/ur5e_ik_dataset.npz"
MODEL_DIR    = "model"
MODEL_PATH   = f"{MODEL_DIR}/ik_net.pth"
SCALER_PATH  = f"{MODEL_DIR}/scaler.npz"
LOG_PATH     = f"{MODEL_DIR}/training_log.csv"
CURVE_PATH   = f"{MODEL_DIR}/loss_curve.png"

SEED         = 42
BATCH_SIZE   = 256
EPOCHS       = 200          # OneCycleLR runs full schedule; best weights saved
MAX_LR       = 3e-3
WEIGHT_DECAY = 1e-4
INPUT_NOISE  = 0.02         # Gaussian noise σ added to normalised inputs during training
TRAIN_FRAC   = 0.80
VAL_FRAC     = 0.10         # remaining 10% is test


# ── Model ─────────────────────────────────────────────────────────────────────
class IKNet(nn.Module):
    """
    MLP: 9D pose (position + 6D rotation) → 12D sin/cos of joint angles.
    Input normalization is applied externally (X is normalized before feeding).
    Output is sin/cos values, always in [-1, 1], no output normalization needed.
    """

    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(9, 512),   nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 512), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(512, 256), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 12),  nn.Tanh(),  # bound output to (-1, 1) — matches sin/cos range
        )

    def forward(self, x):
        return self.net(x)


def sincos_encode(angles: np.ndarray) -> np.ndarray:
    """(N, 6) angles → (N, 12) [sin(q1)...sin(q6), cos(q1)...cos(q6)]"""
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)


def sincos_decode(sincos: np.ndarray) -> np.ndarray:
    """(N, 12) sin/cos → (N, 6) angles via atan2, in [-π, π]."""
    sins = sincos[:, :6]
    coss = sincos[:, 6:]
    return np.arctan2(sins, coss).astype(np.float32)


# ── Data helpers ──────────────────────────────────────────────────────────────
def load_and_split(path: str, seed: int):
    """Load npz, build X (9D pose) and y_sincos (12D encoding), split into train/val/test."""
    npz = np.load(path)
    joint_angles = npz["joint_angles"].astype(np.float32)
    ee_positions = npz["ee_positions"].astype(np.float32)
    ee_rot6d     = npz["ee_rot6d"].astype(np.float32)

    X     = np.concatenate([ee_positions, ee_rot6d], axis=1)  # (N, 9)
    y_raw = joint_angles
    y_sc  = sincos_encode(joint_angles)

    N   = len(X)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(N)

    n_train = int(N * TRAIN_FRAC)
    n_val   = int(N * VAL_FRAC)

    tr = idx[:n_train]
    vl = idx[n_train:n_train + n_val]
    te = idx[n_train + n_val:]

    return (X[tr], y_sc[tr], y_raw[tr],
            X[vl], y_sc[vl], y_raw[vl],
            X[te], y_sc[te], y_raw[te])


def fit_input_scaler(X_train: np.ndarray):
    mean = X_train.mean(0)
    std  = X_train.std(0) + 1e-8
    return mean, std


def normalize_X(X, mean, std):
    return (X - mean) / std


def to_tensor(*arrays):
    return [torch.from_numpy(a) for a in arrays]


# ── Training ──────────────────────────────────────────────────────────────────
def train_epoch(model, loader, optimizer, scheduler, criterion, device, noise_std):
    model.train()
    total = 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        # Add small Gaussian noise to inputs for regularisation
        if noise_std > 0:
            Xb = Xb + torch.randn_like(Xb) * noise_std
        optimizer.zero_grad()
        loss = criterion(model(Xb), yb)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total += loss.item() * len(Xb)
    return total / len(loader.dataset)


@torch.no_grad()
def eval_epoch(model, loader, criterion, device):
    model.eval()
    total = 0.0
    for Xb, yb in loader:
        Xb, yb = Xb.to(device), yb.to(device)
        total += criterion(model(Xb), yb).item() * len(Xb)
    return total / len(loader.dataset)


# ── FK error helper ───────────────────────────────────────────────────────────
def compute_fk_error(model_nn, X_test_norm, X_test_raw, device, n_eval=2000):
    """Compute mean EE position error (metres) by running FK on predicted joints."""
    try:
        import mujoco

        mj_model = mujoco.MjModel.from_xml_path("ur5e/ur5e.xml")
        mj_data  = mujoco.MjData(mj_model)
        site_id  = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, "attachment_site")

        model_nn.eval()
        with torch.no_grad():
            pred_sc = model_nn(torch.from_numpy(X_test_norm[:n_eval]).to(device)).cpu().numpy()

        pred_joints = sincos_decode(pred_sc)
        true_pos    = X_test_raw[:n_eval, :3]

        pos_errors = []
        for i in range(n_eval):
            mj_data.qpos[:6] = pred_joints[i].astype(np.float64)
            mujoco.mj_forward(mj_model, mj_data)
            err = np.linalg.norm(mj_data.site_xpos[site_id] - true_pos[i])
            pos_errors.append(err)

        return float(np.mean(pos_errors))
    except Exception as e:
        print(f"  [FK error skipped: {e}]")
        return None


# ── Evaluation ────────────────────────────────────────────────────────────────
def evaluate_test(model, X_test_norm, y_test_raw, device):
    """RMSE in joint angle space (radians), decoded from sin/cos predictions."""
    model.eval()
    with torch.no_grad():
        pred_sc = model(torch.from_numpy(X_test_norm).to(device)).cpu().numpy()

    pred = sincos_decode(pred_sc)
    true = y_test_raw

    diff = np.arctan2(np.sin(pred - true), np.cos(pred - true))
    per_joint_rmse = np.sqrt((diff ** 2).mean(axis=0))
    overall_rmse   = np.sqrt((diff ** 2).mean())

    print("\n── Test Set Evaluation ──────────────────────────────────────")
    joint_names = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
    for j, name in enumerate(joint_names):
        print(f"  {name:16s}  RMSE = {per_joint_rmse[j]:.4f} rad  ({np.degrees(per_joint_rmse[j]):.2f}°)")
    print(f"\n  Overall RMSE : {overall_rmse:.4f} rad  ({np.degrees(overall_rmse):.2f}°)")
    return per_joint_rmse, overall_rmse


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print(f"Loading data from {DATA_PATH} ...")
    (X_train, y_train_sc, y_train_raw,
     X_val,   y_val_sc,   y_val_raw,
     X_test,  y_test_sc,  y_test_raw) = load_and_split(DATA_PATH, SEED)
    print(f"  Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")

    X_mean, X_std = fit_input_scaler(X_train)
    np.savez(SCALER_PATH, X_mean=X_mean, X_std=X_std)
    print(f"Scaler saved → {SCALER_PATH}")

    X_train_n = normalize_X(X_train, X_mean, X_std)
    X_val_n   = normalize_X(X_val,   X_mean, X_std)
    X_test_n  = normalize_X(X_test,  X_mean, X_std)

    train_ds = TensorDataset(*to_tensor(X_train_n, y_train_sc))
    val_ds   = TensorDataset(*to_tensor(X_val_n,   y_val_sc))
    train_dl = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    val_dl   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)

    model     = IKNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=MAX_LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=MAX_LR, epochs=EPOCHS, steps_per_epoch=len(train_dl),
        pct_start=0.3, anneal_strategy="cos",
    )
    criterion = nn.MSELoss()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nStarting training: {EPOCHS} epochs, batch={BATCH_SIZE}, max_lr={MAX_LR}")
    print(f"  Architecture: 9→512→512→512→256→256→12 (sin/cos output, Tanh)")
    print(f"  Parameters  : {n_params:,}")
    print(f"  Input noise : σ={INPUT_NOISE} (normalised space)")

    train_losses, val_losses = [], []
    best_val   = float("inf")
    best_epoch = 0

    log_rows = [["epoch", "train_loss", "val_loss", "lr", "elapsed_s"]]
    t0 = time.time()

    for epoch in range(1, EPOCHS + 1):
        tr_loss = train_epoch(model, train_dl, optimizer, scheduler, criterion, device, INPUT_NOISE)
        vl_loss = eval_epoch(model, val_dl, criterion, device)
        elapsed = time.time() - t0
        cur_lr  = optimizer.param_groups[0]["lr"]

        train_losses.append(tr_loss)
        val_losses.append(vl_loss)
        log_rows.append([epoch, f"{tr_loss:.6f}", f"{vl_loss:.6f}", f"{cur_lr:.2e}", f"{elapsed:.1f}"])

        if epoch % 10 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{EPOCHS}  train={tr_loss:.5f}  val={vl_loss:.5f}"
                  f"  lr={cur_lr:.2e}  ({elapsed:.0f}s)")

        if vl_loss < best_val:
            best_val   = vl_loss
            best_epoch = epoch
            torch.save(model.state_dict(), MODEL_PATH)

    # Load best weights
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    print(f"\nBest model → {MODEL_PATH}  (epoch {best_epoch}, val={best_val:.6f})")

    with open(LOG_PATH, "w", newline="") as f:
        csv.writer(f).writerows(log_rows)
    print(f"Training log → {LOG_PATH}")

    plt.figure(figsize=(9, 4))
    plt.plot(train_losses, label="train")
    plt.plot(val_losses,   label="val")
    plt.axvline(best_epoch - 1, color="gray", linestyle="--", label=f"best (ep {best_epoch})")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss (sin/cos space)")
    plt.title("IKNet Training — UR5e (6D rotation input, sin/cos output)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(CURVE_PATH, dpi=120)
    plt.close()
    print(f"Loss curve → {CURVE_PATH}")

    evaluate_test(model, X_test_n, y_test_raw, device)

    print("\nComputing FK position error on test set (first 2000 samples)...")
    fk_err = compute_fk_error(model, X_test_n, X_test, device)
    if fk_err is not None:
        print(f"  Mean EE position error: {fk_err*100:.2f} cm ({fk_err*1000:.1f} mm)")
    print("─────────────────────────────────────────────────────────────\n")


if __name__ == "__main__":
    main()
