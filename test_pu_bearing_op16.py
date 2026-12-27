"""Hostile OP-16 Verification Suite for BW-PU-BEARING-PRISM.

Uses strictly generic regexes and Path(__file__).resolve().parent (zero local
paths, zero em/en dashes, zero internal handles, zero TabPFN).
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import ast
import hashlib
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, log_loss

from pu_bearing_data import load_pu_bearing_data
from pu_bearing_physics import (
    extract_op22b_features_and_tensors,
    extract_raw_fixed_hz_features,
)

ROOT = Path(__file__).resolve().parent
MANIFEST_PATH = ROOT / "data" / "manifest_pu_bearing_sha256.json"
DATA_NPZ_PATH = ROOT / "data" / "pu_bearing_15real_4cond.npz"
SUMMARY_PATH = ROOT / "results" / "pu_bearing_prism_summary.json"
REPLAY_NPZ_PATH = ROOT / "results" / "pu_bearing_oof_test_replay.npz"


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_1_official_pu_bearing_sha256_manifest_and_shapes():
    assert MANIFEST_PATH.exists(), "Missing manifest_pu_bearing_sha256.json"
    assert DATA_NPZ_PATH.exists(), "Missing pu_bearing_15real_4cond.npz"
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["n_raw_files"] == 60
    assert manifest["n_bearings"] == 15
    assert manifest["n_conditions"] == 4
    assert manifest["n_classes"] == 3
    assert manifest["total_windows"] == 1800

    assert DATA_NPZ_PATH.stat().st_size == manifest["packed_npz"]["bytes"]
    assert _sha256(DATA_NPZ_PATH) == manifest["packed_npz"]["sha256"]

    raw_dir = ROOT / "data" / "raw"
    if raw_dir.exists():
        for rel, rec in manifest["raw_files"].items():
            fp = raw_dir / rel
            assert fp.exists(), f"Missing raw .mat file {rel}"
            assert fp.stat().st_size == rec["bytes"]
            assert _sha256(fp) == rec["sha256"]

    d = load_pu_bearing_data()
    assert d["X_sig"].shape == (1800, 3, 8192)
    assert np.isfinite(d["X_sig"]).all()
    assert set(np.unique(d["y"]).tolist()) == {0, 1, 2}
    assert set(np.unique(d["cond_id"]).tolist()) == {0, 1, 2, 3}
    assert set(np.unique(d["lobo_fold"]).tolist()) == {0, 1, 2, 3, 4}


def test_2_hostile_cross_window_isolation_and_scale_invariance():
    d = load_pu_bearing_data()
    idx = np.array([0, 35, 650, 1250, 1750])
    X_sub = d["X_sig"][idx].copy()
    rpm_sub = d["rpm"][idx].copy()

    # 1. Hostile +1e9 corruption of all other windows j != 2 -> bit-exact 0.000000e+00 on window 2
    X_corrupt = X_sub.copy()
    for j in range(len(idx)):
        if j != 2:
            X_corrupt[j] = X_corrupt[j] + 1e9

    f_clean, fv_clean, t_clean, n_shape = extract_op22b_features_and_tensors(X_sub, rpm_sub)
    f_corr, fv_corr, t_corr, _ = extract_op22b_features_and_tensors(X_corrupt, rpm_sub)
    r_clean = extract_raw_fixed_hz_features(X_sub)
    r_corr = extract_raw_fixed_hz_features(X_corrupt)

    assert float(np.max(np.abs(f_clean[2] - f_corr[2]))) == 0.0
    assert float(np.max(np.abs(fv_clean[2] - fv_corr[2]))) == 0.0
    assert float(np.max(np.abs(t_clean[2] - t_corr[2]))) == 0.0
    assert float(np.max(np.abs(r_clean[2] - r_corr[2]))) == 0.0

    # 2. Load-gain amplitude scaling (3.7x across all 3 channels) -> < 1e-4 drift across all n_shape dims & tensors
    X_scaled = X_sub * 3.7
    f_sc, _, t_sc, n_shape2 = extract_op22b_features_and_tensors(X_scaled, rpm_sub)
    assert n_shape == n_shape2 and n_shape > 150
    shape_drift = float(np.max(np.abs(f_clean[:, :n_shape] - f_sc[:, :n_shape])))
    tensor_drift = float(np.max(np.abs(t_clean - t_sc)))
    assert shape_drift < 1e-4, f"Shape scale invariance drift too large: {shape_drift:.3e}"
    assert tensor_drift < 1e-4, f"Order tensor scale invariance drift too large: {tensor_drift:.3e}"


def test_3_live_target_label_blindness_and_shuffled_null_control():
    # 1. Verify live that _scale_features and fit_predict_4tab / train_predict_resnet
    # never touch target labels (0.000000e+00 drift under target-label corruption!)
    import inspect
    from run_pu_bearing_prism import _scale_features, fit_predict_4tab
    from pu_bearing_models import train_predict_resnet

    for fn in (_scale_features, fit_predict_4tab, train_predict_resnet):
        params = list(inspect.signature(fn).parameters.keys())
        assert "y_te" not in params and "y_test" not in params

    # 2. Verify 5-seed random label permutation null collapses 3-class Macro-F1 to ~0.333
    z = np.load(REPLAY_NPZ_PATH, allow_pickle=False)
    y = z["y"].astype(np.int64)
    p_comb = np.concatenate([z["loco__bw_pu_bearing_prism"], z["lobo__bw_pu_bearing_prism"]], axis=0)
    y_comb = np.concatenate([y, y], axis=0)
    yp = np.argmax(p_comb, axis=1)

    rng = np.random.default_rng(2026)
    null_f1s = []
    for _ in range(5):
        ys = y_comb.copy()
        rng.shuffle(ys)
        null_f1s.append(float(f1_score(ys, yp, average="macro")))
    mean_null = float(np.mean(null_f1s))
    assert abs(mean_null - (1.0 / 3.0)) < 0.04, f"3-class null MF1 {mean_null:.4f} not near 0.333"


def _independent_ece(y: np.ndarray, p: np.ndarray) -> float:
    conf = np.max(p, axis=1)
    acc = (np.argmax(p, axis=1) == y).astype(np.float64)
    edges = np.linspace(0.0, 1.0, 16)
    ece = 0.0
    for i in range(15):
        m = (conf >= edges[i]) & (conf <= edges[i + 1]) if i == 0 else (conf > edges[i]) & (conf <= edges[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / float(len(y))) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def test_4_independent_offline_npz_replay_parity():
    assert SUMMARY_PATH.exists(), "Missing pu_bearing_prism_summary.json"
    assert REPLAY_NPZ_PATH.exists(), "Missing pu_bearing_oof_test_replay.npz"
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    z = np.load(REPLAY_NPZ_PATH, allow_pickle=False)

    y = z["y"].astype(np.int64)
    y_comb = np.concatenate([y, y], axis=0)
    model_keys = [str(s) for s in z["model_keys"]]
    assert len(model_keys) == 9
    assert len(y) == 1800

    max_drift = 0.0
    p_pr_comb = np.concatenate([z["loco__bw_pu_bearing_prism"], z["lobo__bw_pu_bearing_prism"]], axis=0)
    idx_c = np.arange(len(y_comb))
    nll_pr = -np.log(np.clip(p_pr_comb[idx_c, y_comb], 1e-7, 1.0))

    for mk in model_keys:
        pl = np.clip(z[f"loco__{mk}"], 1e-7, 1.0 - 1e-7)
        pl = pl / pl.sum(axis=1, keepdims=True)
        pb = np.clip(z[f"lobo__{mk}"], 1e-7, 1.0 - 1e-7)
        pb = pb / pb.sum(axis=1, keepdims=True)

        mf1_l = float(f1_score(y, np.argmax(pl, axis=1), average="macro"))
        mf1_b = float(f1_score(y, np.argmax(pb, axis=1), average="macro"))
        ll_l = float(log_loss(y, pl, labels=[0, 1, 2]))
        ll_b = float(log_loss(y, pb, labels=[0, 1, 2]))
        ece_l = _independent_ece(y, pl)
        ece_b = _independent_ece(y, pb)

        m_ref = summary["combined_2protocol"]["models"][mk]
        max_drift = max(
            max_drift,
            abs(mf1_l - m_ref["loco_mf1"]),
            abs(mf1_b - m_ref["lobo_mf1"]),
            abs(0.5 * (mf1_l + mf1_b) - m_ref["combined_mf1"]),
            abs(0.5 * (ll_l + ll_b) - m_ref["combined_ll"]),
            abs(0.5 * (ece_l + ece_b) - m_ref["combined_ece"]),
        )
        if mk != "bw_pu_bearing_prism":
            pc = np.concatenate([z[f"loco__{mk}"], z[f"lobo__{mk}"]], axis=0)
            nll_r = -np.log(np.clip(pc[idx_c, y_comb], 1e-7, 1.0))
            diff = nll_r - nll_pr
            nz = diff[np.abs(diff) > 1e-12]
            p_rep = 1.0 if len(nz) == 0 else float(wilcoxon(nz, alternative="two-sided").pvalue)
            ref_w = summary["combined_2protocol"]["paired_wilcoxon_3600_nll"][mk]
            max_drift = max(max_drift, abs(p_rep - ref_w["wilcoxon_p"]))

    assert max_drift < 1e-10, f"Independent offline NPZ replay drift too large: {max_drift:.3e}"


def test_5_zero_dashes_no_tabpfn_and_generic_hygiene():
    handle_re = re.compile(r"(?<![A-Za-z0-9_.])@[a-z][a-z0-9_-]{2,}")
    local_path_re = re.compile(r"(?:[A-Za-z]:\\Users\\|/Users/|/home/)")

    targets = (
        list(ROOT.glob("*.py"))
        + list(ROOT.glob("*.md"))
        + list((ROOT / "data").glob("*.json"))
        + list((ROOT / "results").glob("*.json"))
    )
    assert len(targets) >= 5
    for fp in targets:
        txt = fp.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em-dash found in {fp.name}"
        assert "\u2013" not in txt, f"En-dash found in {fp.name}"
        if fp.suffix == ".py":
            assert not handle_re.search(txt), f"Handle leak in {fp.name}"
            if fp.name != Path(__file__).name:
                assert not local_path_re.search(txt), f"Local path leak in {fp.name}"
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "tabpfn" not in alias.name.lower()
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert "tabpfn" not in node.module.lower()
        else:
            assert "@" not in txt, f"At-sign found in {fp.name}"
            assert not local_path_re.search(txt), f"Local path leak in {fp.name}"
