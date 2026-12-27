"""Official Paderborn University Real-Damage Bearing Data Loader & SHA-256 Manifest Builder.

Fetches all 60 verbatim official 64 kHz .mat recordings from Kaggle mirror
dippatel03/paderborn-db (Lessmeier et al., PHME 2016 KAt-DataCenter):
- 15 canonical real-damage bearings:
  - 5 Healthy: K001, K002, K003, K004, K005 (class 0)
  - 5 Real Outer-Race Damage: KA04, KA15, KA16, KA22, KA30 (class 1)
  - 5 Real Inner-Race Damage: KI04, KI14, KI16, KI18, KI21 (class 2)
- All 4 official operating conditions:
  - N09_M07_F10 (900 RPM, 0.7 Nm, 1000 N)
  - N15_M01_F10 (1500 RPM, 0.1 Nm, 1000 N)
  - N15_M07_F04 (1500 RPM, 0.7 Nm, 400 N)
  - N15_M07_F10 (1500 RPM, 0.7 Nm, 1000 N)
Pins all 60 raw .mat SHA-256 digests in data/manifest_pu_bearing_sha256.json and
extracts 30 strictly non-overlapping 8,192-sample (128 ms) 3-channel 64 kHz
windows [vibration_1, phase_current_1, phase_current_2] per recording (1,800
windows total) into data/pu_bearing_15real_4cond.npz.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import hashlib
import json
import subprocess
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import scipy.io as sio

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
MANIFEST_PATH = DATA_DIR / "manifest_pu_bearing_sha256.json"
NPZ_PATH = DATA_DIR / "pu_bearing_15real_4cond.npz"

FS = 64000.0
WIN_LEN = 8192
N_WINS_PER_FILE = 30

# Canonical Lessmeier et al. (PHME 2016) 15 real-damage bearings (5 per class)
BEARINGS = [
    ("K001", 0, 0), ("K002", 0, 1), ("K003", 0, 2), ("K004", 0, 3), ("K005", 0, 4),
    ("KA04", 1, 0), ("KA15", 1, 1), ("KA16", 1, 2), ("KA22", 1, 3), ("KA30", 1, 4),
    ("KI04", 2, 0), ("KI14", 2, 1), ("KI16", 2, 2), ("KI18", 2, 3), ("KI21", 2, 4),
]
CLASS_NAMES = ["Healthy", "Real_OR_Damage", "Real_IR_Damage"]

CONDITIONS = [
    ("N09_M07_F10", 900.0, 0.7, 1000.0),
    ("N15_M01_F10", 1500.0, 0.1, 1000.0),
    ("N15_M07_F04", 1500.0, 0.7, 400.0),
    ("N15_M07_F10", 1500.0, 0.7, 1000.0),
]

KAGGLE_DATASET = "dippatel03/paderborn-db"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_one(bearing: str, cond: str) -> Path:
    rel = f"{bearing}/{cond}_{bearing}_1.mat"
    dest_dir = RAW_DIR / bearing
    dest_dir.mkdir(parents=True, exist_ok=True)
    mat_path = dest_dir / f"{cond}_{bearing}_1.mat"
    if mat_path.exists() and mat_path.stat().st_size > 1_000_000:
        return mat_path

    # Kaggle CLI downloads directly to dest_dir (possibly as .mat.zip or .mat)
    cmd = [
        sys.executable, "-m", "kaggle.cli", "datasets", "download",
        KAGGLE_DATASET, "-f", rel, "-p", str(RAW_DIR), "--force",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Failed downloading {rel}: {res.stderr.strip()}")

    # Check if downloaded into RAW_DIR or RAW_DIR/bearing or zipped
    candidates = [
        dest_dir / f"{cond}_{bearing}_1.mat",
        RAW_DIR / f"{cond}_{bearing}_1.mat",
        dest_dir / f"{cond}_{bearing}_1.mat.zip",
        RAW_DIR / f"{cond}_{bearing}_1.mat.zip",
    ]
    for c in candidates:
        if c.exists():
            if c.suffix == ".zip":
                with zipfile.ZipFile(c) as zf:
                    zf.extractall(dest_dir)
                c.unlink()
            elif c != mat_path:
                c.replace(mat_path)
    if not mat_path.exists():
        # Search recursively for extracted file
        found = list(dest_dir.rglob(f"{cond}_{bearing}_1.mat"))
        if found:
            found[0].replace(mat_path)
    if not mat_path.exists():
        raise FileNotFoundError(f"Could not locate downloaded file {mat_path}")
    return mat_path


def _parse_mat_recording(mat_path: Path) -> tuple[np.ndarray, float]:
    """Extract [vibration_1, phase_current_1, phase_current_2] (3, N) & mean RPM."""
    m = sio.loadmat(str(mat_path))
    keys = [k for k in m.keys() if not k.startswith("__")]
    struct = m[keys[0]][0, 0]
    Y = struct["Y"][0]
    channels = {}
    for i in range(len(Y)):
        nm = str(Y[i]["Name"][0]) if Y[i]["Name"].size else ""
        channels[nm] = np.asarray(Y[i]["Data"], dtype=np.float64).reshape(-1)
    vib = channels["vibration_1"]
    c1 = channels["phase_current_1"]
    c2 = channels["phase_current_2"]
    rpm = float(np.mean(channels["speed"]))
    n_min = min(len(vib), len(c1), len(c2))
    needed = N_WINS_PER_FILE * WIN_LEN
    if n_min < needed:
        raise ValueError(f"{mat_path.name} too short: {n_min} < {needed}")
    # Slice centered steady-state segment of length needed
    start = (n_min - needed) // 2
    sig = np.vstack([
        vib[start : start + needed],
        c1[start : start + needed],
        c2[start : start + needed],
    ])
    if not np.isfinite(sig).all():
        raise ValueError(f"Non-finite values in {mat_path.name}")
    # Reshape to (N_WINS_PER_FILE, 3, WIN_LEN)
    wins = sig.reshape(3, N_WINS_PER_FILE, WIN_LEN).transpose(1, 0, 2).astype(np.float32)
    return wins, rpm


def build_manifest_and_npz() -> dict:
    """Download all 60 verbatim official .mat files, pin SHA-256, and pack NPZ."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [(b, c) for b, _, _ in BEARINGS for c, _, _, _ in CONDITIONS]
    print(f"[INFO] Ensuring all {len(jobs)} official Paderborn 64 kHz .mat files are present...")

    paths = {}
    with ThreadPoolExecutor(max_workers=5) as ex:
        fut_map = {ex.submit(_download_one, b, c): (b, c) for b, c in jobs}
        done_n = 0
        for fut in as_completed(fut_map):
            b, c = fut_map[fut]
            paths[(b, c)] = fut.result()
            done_n += 1
            if done_n % 15 == 0 or done_n == len(jobs):
                print(f"  [{done_n:2d}/{len(jobs)}] verified on disk")

    all_wins = []
    all_labels = []
    all_conds = []
    all_bearings = []
    all_folds = []
    all_rpms = []
    raw_records = {}

    for b_idx, (b_name, y_cls, lobo_fold) in enumerate(BEARINGS):
        for c_idx, (c_name, nom_rpm, torque_nm, force_n) in enumerate(CONDITIONS):
            mp = paths[(b_name, c_name)]
            rel = f"{b_name}/{c_name}_{b_name}_1.mat"
            wins, meas_rpm = _parse_mat_recording(mp)
            all_wins.append(wins)
            all_labels.append(np.full(N_WINS_PER_FILE, y_cls, dtype=np.int8))
            all_conds.append(np.full(N_WINS_PER_FILE, c_idx, dtype=np.int8))
            all_bearings.append(np.full(N_WINS_PER_FILE, b_idx, dtype=np.int8))
            all_folds.append(np.full(N_WINS_PER_FILE, lobo_fold, dtype=np.int8))
            all_rpms.append(np.full(N_WINS_PER_FILE, meas_rpm, dtype=np.float32))
            raw_records[rel] = {
                "bytes": mp.stat().st_size,
                "sha256": sha256_file(mp),
                "bearing": b_name,
                "class_id": y_cls,
                "class_name": CLASS_NAMES[y_cls],
                "lobo_fold": lobo_fold,
                "condition": c_name,
                "nominal_rpm": nom_rpm,
                "measured_rpm": round(meas_rpm, 3),
                "torque_nm": torque_nm,
                "radial_force_n": force_n,
                "n_windows": N_WINS_PER_FILE,
            }

    X_sig = np.concatenate(all_wins, axis=0)      # (1800, 3, 8192) float32
    y = np.concatenate(all_labels, axis=0)         # (1800,) int8
    cond_id = np.concatenate(all_conds, axis=0)    # (1800,) int8
    bearing_id = np.concatenate(all_bearings, axis=0)
    lobo_fold = np.concatenate(all_folds, axis=0)
    rpm = np.concatenate(all_rpms, axis=0)

    NPZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        NPZ_PATH,
        X_sig=X_sig,
        y=y,
        cond_id=cond_id,
        bearing_id=bearing_id,
        lobo_fold=lobo_fold,
        rpm=rpm,
        bearing_names=np.array([b[0] for b in BEARINGS], dtype="U8"),
        cond_names=np.array([c[0] for c in CONDITIONS], dtype="U16"),
        class_names=np.array(CLASS_NAMES, dtype="U20"),
    )
    npz_sha = sha256_file(NPZ_PATH)

    manifest = {
        "benchmark": "Official Paderborn University KAt-DataCenter Real-Damage Bearing Fault Diagnosis (Lessmeier et al., PHME 2016)",
        "source_mirror": f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}",
        "fs_hz": FS,
        "window_len": WIN_LEN,
        "windows_per_file": N_WINS_PER_FILE,
        "n_raw_files": len(raw_records),
        "n_bearings": len(BEARINGS),
        "n_conditions": len(CONDITIONS),
        "n_classes": len(CLASS_NAMES),
        "total_windows": int(len(y)),
        "channels": ["vibration_1", "phase_current_1", "phase_current_2"],
        "packed_npz": {
            "path": "data/pu_bearing_15real_4cond.npz",
            "bytes": NPZ_PATH.stat().st_size,
            "sha256": npz_sha,
        },
        "raw_files": raw_records,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def load_pu_bearing_data() -> dict:
    if not NPZ_PATH.exists():
        build_manifest_and_npz()
    z = np.load(NPZ_PATH, allow_pickle=False)
    return {
        "X_sig": z["X_sig"],
        "y": z["y"],
        "cond_id": z["cond_id"],
        "bearing_id": z["bearing_id"],
        "lobo_fold": z["lobo_fold"],
        "rpm": z["rpm"],
        "bearing_names": [str(s) for s in z["bearing_names"]],
        "cond_names": [str(s) for s in z["cond_names"]],
        "class_names": [str(s) for s in z["class_names"]],
    }


if __name__ == "__main__":
    m = build_manifest_and_npz()
    print(
        f"[DONE] Pinned {m['n_raw_files']} official Paderborn .mat files "
        f"({m['total_windows']} 3-ch 64kHz windows) -> {NPZ_PATH.name} "
        f"({m['packed_npz']['bytes']:,d} B, sha256={m['packed_npz']['sha256'][:16]}...)"
    )
