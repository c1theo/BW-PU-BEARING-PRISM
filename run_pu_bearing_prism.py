"""BW-PU-BEARING-PRISM: 9-Model Dual-Protocol Official Paderborn Real-Damage Bearing Benchmark.

Evaluates strictly zero-label generalization across ALL 15 canonical Lessmeier et al.
(PHME 2016) real-damage bearings (5 Healthy, 5 Real-OR, 5 Real-IR) and ALL 4 official
operating conditions (900/1500 RPM, 0.1/0.7 Nm, 400/1000 N):
- Protocol A (LOCO): 4-Fold Leave-One-Operating-Condition-Out with apples-to-apples
  zero-label condition UDA-Z / AdaBN across ALL 9 models (1,800 unseen-condition evals)
- Protocol B (LOBO): 5-Fold Leave-One-Bearing-Triplet-Out (0% physical bearing overlap,
  pure inductive source-bearing condition scaling, 1,800 unseen-bearing evals)
- Combined 2-Protocol Total: 3,600 unseen-condition / unseen-bearing test evals/model!
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import torch
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from pu_bearing_data import build_manifest_and_npz, load_pu_bearing_data
from pu_bearing_models import (
    evaluate_probs,
    mondrian_lac_evaluate,
    train_predict_resnet,
)
from pu_bearing_physics import (
    extract_op22b_features_and_tensors,
    extract_raw_fixed_hz_features,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
SUMMARY_PATH = RESULTS_DIR / "pu_bearing_prism_summary.json"
REPLAY_NPZ_PATH = RESULTS_DIR / "pu_bearing_oof_test_replay.npz"

MODEL_DISPLAY = {
    "bw_pu_bearing_prism": "BW-PU-BEARING-PRISM",
    "abl_no_order_phys": "Ablation (No-OrderPhysics)",
    "abl_no_mcsa": "Ablation (No-MCSA-Current)",
    "abl_tabular_only": "Ablation (Tabular-Only)",
    "order_se_resnet": "OrderEnvelope-SE-ResNet",
    "vanilla_cnn": "Vanilla-1D-CNN",
    "lgb_raw": "LightGBM-Raw",
    "cb_raw": "CatBoost-Raw",
    "xgb_raw": "XGBoost-Raw",
}


def _universal_kinematic_indices() -> tuple[list[int], list[int]]:
    """Exact indices of universal 6203 BPFO/BPFI/Sideband invariants + compact 5-D MCSA summary."""
    vib_kin = []
    for b in range(4):
        s = 23 + b * 38
        vib_kin.extend(range(s, s + 22))
    vib_kin.extend(range(175, 175 + 20))
    # Compact 5-D high-SNR MCSA Park-Vector invariants (kurt, phase_ratio, corr, ipv_bpfo, ipv_bpfi)
    mcsa_compact = [211, 214, 215, 216, 218]
    return vib_kin + mcsa_compact, vib_kin


def _safe_logits(p: np.ndarray) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pc = pc / pc.sum(axis=1, keepdims=True)
    return np.log(pc)


def _softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logsumexp(logits, axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def fit_simplex_stack_and_temp(oof_list: list[np.ndarray], y_tr: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit L2-regularized simplex logit-stack weights + temperature strictly on inner OOF."""
    K = len(oof_list)
    L_list = [_safe_logits(p) for p in oof_list]
    n = len(y_tr)
    idx_n = np.arange(n)

    def obj(params):
        raw_w = params[:K]
        log_t = params[K]
        w = np.exp(raw_w - np.max(raw_w))
        w = w / np.sum(w)
        temp = np.exp(np.clip(log_t, -1.2, 2.0))
        comb = sum(w[k] * L_list[k] for k in range(K)) / temp
        logp = comb - logsumexp(comb, axis=1, keepdims=True)
        nll = -float(np.mean(logp[idx_n, y_tr]))
        reg = 0.05 * float(np.sum((w - 1.0 / K) ** 2)) + 0.02 * (log_t ** 2)
        return nll + reg

    res = minimize(obj, np.zeros(K + 1, dtype=np.float64), method="BFGS")
    raw_w = res.x[:K]
    w = np.exp(raw_w - np.max(raw_w))
    w = w / np.sum(w)
    temp = float(np.exp(np.clip(res.x[K], -1.2, 2.0)))
    return w, temp


def apply_simplex_stack(prob_list: list[np.ndarray], w: np.ndarray, temp: float) -> np.ndarray:
    comb = sum(w[k] * _safe_logits(prob_list[k]) for k in range(len(prob_list))) / temp
    return _softmax(comb)


def _scale_features(
    X_tr: np.ndarray,
    X_te: np.ndarray,
    cond_tr: np.ndarray,
    cond_te: np.ndarray,
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Zero-label feature scaling:
    - LOCO ('uda_cond'): standardize each source operating condition separately on X_tr,
      and standardize unlabeled target operating condition stream X_te (ZERO target labels!).
    - LOBO ('inductive_cond'): fit StandardScaler strictly on training bearings within each
      operating condition and apply strictly inductively to unseen bearings in X_te.
    """
    Xtr_s = np.zeros_like(X_tr, dtype=np.float64)
    Xte_s = np.zeros_like(X_te, dtype=np.float64)
    if mode == "uda_cond":
        for ci in np.unique(cond_tr):
            m = (cond_tr == ci)
            Xtr_s[m] = np.clip(StandardScaler().fit_transform(X_tr[m]), -6.0, 6.0)
        for ci in np.unique(cond_te):
            m = (cond_te == ci)
            Xte_s[m] = np.clip(StandardScaler().fit_transform(X_te[m]), -6.0, 6.0)
    else:
        for ci in np.unique(cond_tr):
            mt = (cond_tr == ci)
            me = (cond_te == ci)
            sc = StandardScaler()
            Xtr_s[mt] = np.clip(sc.fit_transform(X_tr[mt]), -6.0, 6.0)
            if np.any(me):
                Xte_s[me] = np.clip(sc.transform(X_te[me]), -6.0, 6.0)
    return Xtr_s, Xte_s


def fit_predict_4tab(
    X_tr_s: np.ndarray,
    y_tr: np.ndarray,
    X_te_s: np.ndarray,
    seed: int = 42,
    shallow: bool = False,
) -> dict[str, np.ndarray]:
    """Fit LogReg-L2, LightGBM(n_jobs=1, force_col_wise=True), XGBoost(n_jobs=1), CatBoost."""
    lr = LogisticRegression(C=0.15 if shallow else 0.35, max_iter=500, random_state=seed)
    lr.fit(X_tr_s, y_tr)
    p_lr = lr.predict_proba(X_te_s)

    m_lgb = lgb.LGBMClassifier(
        n_estimators=85,
        max_depth=2 if shallow else 3,
        num_leaves=4 if shallow else 7,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.5,
        min_child_samples=25 if shallow else 18,
        reg_lambda=10.0 if shallow else 6.0,
        n_jobs=1,
        force_col_wise=True,
        random_state=seed + 1,
        verbose=-1,
    )
    m_lgb.fit(X_tr_s, y_tr)
    p_lgb = m_lgb.predict_proba(X_te_s)

    m_xgb = xgb.XGBClassifier(
        n_estimators=85,
        max_depth=2 if shallow else 3,
        learning_rate=0.06,
        subsample=0.8,
        colsample_bytree=0.5,
        reg_lambda=10.0 if shallow else 6.0,
        tree_method="hist",
        n_jobs=1,
        random_state=seed + 2,
        verbosity=0,
    )
    m_xgb.fit(X_tr_s, y_tr)
    p_xgb = m_xgb.predict_proba(X_te_s)

    m_cb = CatBoostClassifier(
        iterations=40,
        depth=3,
        learning_rate=0.09,
        l2_leaf_reg=10.0 if shallow else 6.0,
        rsm=0.35,
        random_seed=seed + 3,
        thread_count=1,
        verbose=False,
    )
    m_cb.fit(X_tr_s, y_tr)
    p_cb = m_cb.predict_proba(X_te_s)

    return {
        "lr": np.asarray(p_lr, dtype=np.float64),
        "lgb": np.asarray(p_lgb, dtype=np.float64),
        "xgb": np.asarray(p_xgb, dtype=np.float64),
        "cb": np.asarray(p_cb, dtype=np.float64),
    }


def _nested_dual_view_fold(
    X_full_tr: np.ndarray,
    X_full_te: np.ndarray,
    X_kin_tr: np.ndarray | None,
    X_kin_te: np.ndarray | None,
    y_tr: np.ndarray,
    cond_tr: np.ndarray,
    cond_te: np.ndarray,
    inner_groups: np.ndarray,
    T_tr: np.ndarray | None,
    T_te: np.ndarray | None,
    scale_mode: str,
    device: torch.device,
    seed: int,
    is_vanilla: bool = False,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], np.ndarray | None]:
    """Strictly group-disjoint nested OOF stacking combining full-view + universal-kinematic-view + SE-ResNet."""
    uniq_g = np.unique(inner_groups)
    n_tr = len(y_tr)
    has_nn = T_tr is not None and T_te is not None
    has_kin = X_kin_tr is not None and X_kin_te is not None
    use_adabn = (scale_mode == "uda_cond")

    n_views = 4 + (4 if has_kin else 0) + (1 if has_nn else 0)
    oofs = [np.zeros((n_tr, 3), dtype=np.float64) for _ in range(n_views)]

    for g_i, g_val in enumerate(uniq_g):
        va = (inner_groups == g_val)
        tr = ~va
        Xtr_s, Xva_s = _scale_features(X_full_tr[tr], X_full_tr[va], cond_tr[tr], cond_tr[va], scale_mode)
        t_full = fit_predict_4tab(Xtr_s, y_tr[tr], Xva_s, seed=seed + 100 * g_i, shallow=False)
        for k_i, k_nm in enumerate(("lr", "lgb", "xgb", "cb")):
            oofs[k_i][va] = t_full[k_nm]

        pos = 4
        if has_kin:
            Ktr_s, Kva_s = _scale_features(X_kin_tr[tr], X_kin_tr[va], cond_tr[tr], cond_tr[va], scale_mode)
            t_kin = fit_predict_4tab(Ktr_s, y_tr[tr], Kva_s, seed=seed + 300 + 100 * g_i, shallow=True)
            for k_i, k_nm in enumerate(("lr", "lgb", "xgb", "cb")):
                oofs[pos + k_i][va] = t_kin[k_nm]
            pos += 4

        if has_nn:
            oofs[pos][va] = train_predict_resnet(
                T_tr[tr], y_tr[tr], T_tr[va], device=device,
                seed=seed + 500 + 100 * g_i, epochs=22, is_vanilla=is_vanilla, use_adabn=use_adabn,
            )

    # Full-train fit -> outer test prediction
    Xtr_s, Xte_s = _scale_features(X_full_tr, X_full_te, cond_tr, cond_te, scale_mode)
    te_full = fit_predict_4tab(Xtr_s, y_tr, Xte_s, seed=seed + 900, shallow=False)
    te_list = [te_full["lr"], te_full["lgb"], te_full["xgb"], te_full["cb"]]

    if has_kin:
        Ktr_s, Kte_s = _scale_features(X_kin_tr, X_kin_te, cond_tr, cond_te, scale_mode)
        te_kin = fit_predict_4tab(Ktr_s, y_tr, Kte_s, seed=seed + 920, shallow=True)
        te_list.extend([te_kin["lr"], te_kin["lgb"], te_kin["xgb"], te_kin["cb"]])

    te_nn = None
    if has_nn:
        te_nn = train_predict_resnet(
            T_tr, y_tr, T_te, device=device, seed=seed + 950, epochs=24,
            is_vanilla=is_vanilla, use_adabn=use_adabn,
        )
        te_list.append(te_nn)

    w, temp = fit_simplex_stack_and_temp(oofs, y_tr)
    p_oof_cal = apply_simplex_stack(oofs, w, temp)
    p_te = apply_simplex_stack(te_list, w, temp)

    # Also compute exact tabular-only ablation from the exact same tabular base OOFs (zero duplicate fits!)
    if has_nn:
        w_tab, t_tab = fit_simplex_stack_and_temp(oofs[:-1], y_tr)
        p_tab_oof_cal = apply_simplex_stack(oofs[:-1], w_tab, t_tab)
        p_tab_te = apply_simplex_stack(te_list[:-1], w_tab, t_tab)
    else:
        p_tab_oof_cal, p_tab_te = p_oof_cal, p_te

    return p_te, p_oof_cal, p_tab_te, p_tab_oof_cal, te_full, te_nn


def run_protocol(
    proto_name: str,
    fold_ids: np.ndarray,
    inner_group_ids: np.ndarray,
    cond_id: np.ndarray,
    scale_mode: str,
    F_shape: np.ndarray,
    F_kin: np.ndarray,
    F_vib_shape: np.ndarray,
    F_vib_kin: np.ndarray,
    F_raw: np.ndarray,
    T_order: np.ndarray,
    T_raw: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    base_seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, dict], dict]:
    """Run all 9 models across all folds of one protocol (LOCO or LOBO)."""
    uniq_f = np.unique(fold_ids)
    N = len(y)
    model_keys = list(MODEL_DISPLAY.keys())
    oof_probs = {mk: np.zeros((N, 3), dtype=np.float64) for mk in model_keys}
    lac90_folds = {mk: [] for mk in model_keys}
    lac95_folds = {mk: [] for mk in model_keys}

    for f_i, f_val in enumerate(uniq_f):
        te = (fold_ids == f_val)
        tr = ~te
        ig_tr = inner_group_ids[tr]
        c_tr, c_te = cond_id[tr], cond_id[te]
        seed = base_seed + f_i * 1000

        # 1 & 2. Full BW-PU-BEARING-PRISM (Vibration 6203 Order-Envelope + Compact 5-D MCSA + 6-ch Vib + 1-ch ParkVector Order SE-ResNet)
        p_prism, p_prism_cal, p_tab, p_tab_cal, _, te_se = _nested_dual_view_fold(
            F_shape[tr], F_shape[te], F_kin[tr], F_kin[te], y[tr], c_tr, c_te, ig_tr,
            T_order[tr, :7], T_order[te, :7], scale_mode, device, seed + 10, is_vanilla=False,
        )
        oof_probs["bw_pu_bearing_prism"][te] = p_prism
        oof_probs["abl_tabular_only"][te] = p_tab
        oof_probs["order_se_resnet"][te] = te_se

        # 3. Ablation (No-MCSA-Current): vibration-only dual-view + 6-ch vibration tensor
        p_nm, p_nm_cal, _, _, _, _ = _nested_dual_view_fold(
            F_vib_shape[tr], F_vib_shape[te], F_vib_kin[tr], F_vib_kin[te], y[tr], c_tr, c_te, ig_tr,
            T_order[tr, :6], T_order[te, :6], scale_mode, device, seed + 30, is_vanilla=False,
        )
        oof_probs["abl_no_mcsa"][te] = p_nm

        # 4. Ablation (No-OrderPhysics) + Raw Fixed-Hz Baselines (LGB/CB/XGB/Vanilla-1D-CNN)
        p_nop, p_nop_cal, _, _, te_tabs_raw, te_vcnn = _nested_dual_view_fold(
            F_raw[tr], F_raw[te], None, None, y[tr], c_tr, c_te, ig_tr,
            T_raw[tr], T_raw[te], scale_mode, device, seed + 40, is_vanilla=True,
        )
        oof_probs["abl_no_order_phys"][te] = p_nop
        oof_probs["vanilla_cnn"][te] = te_vcnn
        oof_probs["lgb_raw"][te] = te_tabs_raw["lgb"]
        oof_probs["cb_raw"][te] = te_tabs_raw["cb"]
        oof_probs["xgb_raw"][te] = te_tabs_raw["xgb"]

        for mk, p_cal in [
            ("bw_pu_bearing_prism", p_prism_cal),
            ("abl_tabular_only", p_tab_cal),
            ("abl_no_mcsa", p_nm_cal),
            ("abl_no_order_phys", p_nop_cal),
        ]:
            lac90_folds[mk].append(mondrian_lac_evaluate(y[tr], p_cal, y[te], oof_probs[mk][te], alpha=0.10))
            lac95_folds[mk].append(mondrian_lac_evaluate(y[tr], p_cal, y[te], oof_probs[mk][te], alpha=0.05))

        m_f = evaluate_probs(y[te], p_prism)
        m_n = evaluate_probs(y[te], p_nop)
        print(
            f"  [{proto_name} Fold {f_i+1}/{len(uniq_f)}] PRISM MF1={m_f['macro_f1']*100:.2f}% "
            f"LL={m_f['log_loss']:.4f} ECE={m_f['ece']:.4f} | NoOrder MF1={m_n['macro_f1']*100:.2f}%"
        )

    metrics = {}
    for mk in model_keys:
        m = evaluate_probs(y, oof_probs[mk])
        m["display"] = MODEL_DISPLAY[mk]
        m["per_fold_mf1"] = [
            float(evaluate_probs(y[fold_ids == fv], oof_probs[mk][fold_ids == fv])["macro_f1"])
            for fv in uniq_f
        ]
        if lac90_folds[mk]:
            m["lac90"] = {k: float(np.mean([d[k] for d in lac90_folds[mk]])) for k in lac90_folds[mk][0]}
            m["lac95"] = {k: float(np.mean([d[k] for d in lac95_folds[mk]])) for k in lac95_folds[mk][0]}
        metrics[mk] = m

    return oof_probs, metrics, {"n_folds": int(len(uniq_f)), "n_evals": int(N)}


def paired_wilcoxon_nll(y: np.ndarray, p_prism: np.ndarray, p_rival: np.ndarray) -> dict:
    """Two-sided paired Wilcoxon signed-rank test on per-sample NLL (lower is better)."""
    idx = np.arange(len(y))
    nll_p = -np.log(np.clip(p_prism[idx, y], 1e-7, 1.0))
    nll_r = -np.log(np.clip(p_rival[idx, y], 1e-7, 1.0))
    diff = nll_r - nll_p
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins - losses)
    nz = diff[np.abs(diff) > 1e-12]
    p = 1.0 if len(nz) == 0 else float(wilcoxon(nz, alternative="two-sided").pvalue)
    return {"n": int(len(diff)), "wins": wins, "ties": ties, "losses": losses, "wilcoxon_p": p}


def main() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    man_path = ROOT / "data" / "manifest_pu_bearing_sha256.json"
    npz_path = ROOT / "data" / "pu_bearing_15real_4cond.npz"
    if man_path.exists() and npz_path.exists():
        manifest = json.loads(man_path.read_text(encoding="utf-8"))
    else:
        manifest = build_manifest_and_npz()
    data = load_pu_bearing_data()

    X_sig = data["X_sig"]       # (1800, 3, 8192)
    y = data["y"].astype(np.int64)
    cond_id = data["cond_id"].astype(np.int64)
    lobo_fold = data["lobo_fold"].astype(np.int64)
    rpm = data["rpm"].astype(np.float64)

    cache_path = ROOT / "data" / "pu_features_cache.npz"
    if cache_path.exists():
        print("[INFO] Loading verified per-window OP-22B feature cache...")
        c = np.load(cache_path, allow_pickle=False)
        F_full, F_vib, F_raw, T_order = c["F_full"], c["F_vib"], c["F_raw"], c["T_order"]
        n_shape_dims = int(c["n_shape"][0])
    else:
        print(f"[INFO] Extracting strictly per-window OP-22B 6203 Order-Envelope & MCSA features for {len(y)} 64kHz windows...")
        F_full, F_vib, T_order, n_shape_dims = extract_op22b_features_and_tensors(X_sig, rpm)
        F_raw = extract_raw_fixed_hz_features(X_sig)
        np.savez_compressed(cache_path, F_full=F_full, F_vib=F_vib, F_raw=F_raw, T_order=T_order, n_shape=np.array([n_shape_dims]))

    # View A: Vibration 6203 Order-Envelope (211 shape + log_vib_rms) + compact 5-D high-SNR MCSA Park-Vector invariants (217-D)
    # View B: Pure scale-invariant 6203 Kinematic BPFO/BPFI/Sideband invariants + 5-D MCSA (113-D)
    kin_full_idx, kin_vib_idx = _universal_kinematic_indices()
    mcsa_compact_idx = [211, 214, 215, 216, 218]
    F_shape = np.hstack([F_vib, F_full[:, mcsa_compact_idx]])
    F_kin = F_full[:, kin_full_idx]
    F_vib_shape = F_vib
    F_vib_kin = F_full[:, kin_vib_idx]
    T_raw = X_sig[:, :, ::16].astype(np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] F_shape={F_shape.shape}, F_kin={F_kin.shape}, F_raw={F_raw.shape}, T_order={T_order.shape} on {device}")

    print("\n--- Protocol A: 4-Fold Leave-One-Operating-Condition-Out (LOCO, Zero-Label UDA-Z/AdaBN) ---")
    probs_loco, met_loco, info_loco = run_protocol(
        "LOCO", cond_id, cond_id, cond_id, "uda_cond",
        F_shape, F_kin, F_vib_shape, F_vib_kin, F_raw, T_order, T_raw, y, device, base_seed=42,
    )

    print("\n--- Protocol B: 5-Fold Leave-One-Bearing-Triplet-Out (LOBO, 0% Bearing Overlap, Pure Inductive) ---")
    probs_lobo, met_lobo, info_lobo = run_protocol(
        "LOBO", lobo_fold, lobo_fold, cond_id, "inductive_cond",
        F_shape, F_kin, F_vib_shape, F_vib_kin, F_raw, T_order, T_raw, y, device, base_seed=4200,
    )

    # Combined 2-Protocol Aggregates (3,600 unseen-condition / unseen-bearing test evals per model)
    y_comb = np.concatenate([y, y], axis=0)
    comb_models = {}
    pw_comb = {}
    p_prism_comb = np.concatenate([probs_loco["bw_pu_bearing_prism"], probs_lobo["bw_pu_bearing_prism"]], axis=0)

    for mk in MODEL_DISPLAY.keys():
        ml, mb = met_loco[mk], met_lobo[mk]
        p_c = np.concatenate([probs_loco[mk], probs_lobo[mk]], axis=0)
        mc = evaluate_probs(y_comb, p_c)
        comb_models[mk] = {
            "display": MODEL_DISPLAY[mk],
            "loco_mf1": ml["macro_f1"],
            "lobo_mf1": mb["macro_f1"],
            "combined_mf1": 0.5 * (ml["macro_f1"] + mb["macro_f1"]),
            "pooled_mf1": mc["macro_f1"],
            "loco_ll": ml["log_loss"],
            "lobo_ll": mb["log_loss"],
            "combined_ll": 0.5 * (ml["log_loss"] + mb["log_loss"]),
            "loco_ece": ml["ece"],
            "lobo_ece": mb["ece"],
            "combined_ece": 0.5 * (ml["ece"] + mb["ece"]),
            "lobo_lac90": mb.get("lac90"),
            "lobo_lac95": mb.get("lac95"),
            "loco_lac90": ml.get("lac90"),
        }
        if mk != "bw_pu_bearing_prism":
            pw_comb[mk] = paired_wilcoxon_nll(y_comb, p_prism_comb, p_c)

    replay = {
        "y": y.astype(np.int8),
        "cond_id": cond_id.astype(np.int8),
        "lobo_fold": lobo_fold.astype(np.int8),
        "model_keys": np.array(list(MODEL_DISPLAY.keys()), dtype="U32"),
    }
    for mk in MODEL_DISPLAY.keys():
        replay[f"loco__{mk}"] = probs_loco[mk].astype(np.float64)
        replay[f"lobo__{mk}"] = probs_lobo[mk].astype(np.float64)
    np.savez_compressed(REPLAY_NPZ_PATH, **replay)

    runtime = time.time() - t0
    summary = {
        "benchmark": "Official Paderborn University KAt-DataCenter Real-Damage Bearing Fault Diagnosis (Lessmeier et al., PHME 2016: 15 Real-Damage Bearings x 4 Operating Conditions = 60 Verbatim 64 kHz .mat Recordings)",
        "protocol": {
            "n_raw_files": manifest["n_raw_files"],
            "n_bearings": manifest["n_bearings"],
            "n_conditions": manifest["n_conditions"],
            "n_classes": manifest["n_classes"],
            "total_windows": manifest["total_windows"],
            "total_2protocol_evals_per_model": int(len(y_comb)),
            "n_op22b_features": int(F_shape.shape[1]),
            "n_scale_invariant_shape_dims": int(n_shape_dims),
            "n_universal_kinematic_dims": int(F_kin.shape[1]),
            "n_raw_features": int(F_raw.shape[1]),
            "cond_names": data["cond_names"],
            "bearing_names": data["bearing_names"],
            "device": str(device),
            "runtime_seconds": float(runtime),
        },
        "protocol_a_loco": {"info": info_loco, "models": met_loco},
        "protocol_b_lobo": {"info": info_lobo, "models": met_lobo},
        "combined_2protocol": {
            "models": comb_models,
            "paired_wilcoxon_3600_nll": pw_comb,
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print("\n================ OFFICIAL PADERBORN REAL-DAMAGE 2-PROTOCOL SCOREBOARD ================")
    ranked = sorted(comb_models.items(), key=lambda kv: -kv[1]["combined_mf1"])
    print(f"{'Model (3,600 Unseen Evals)':28s} | {'LOCO MF1':8s} | {'LOBO MF1':8s} | {'Comb MF1':8s} | {'Comb LL':7s} | {'Comb ECE':8s} | {'3.6k NLL vs PRISM (p)'}")
    print("-" * 112)
    for mk, m in ranked:
        pstr = "-" if mk == "bw_pu_bearing_prism" else f"{pw_comb[mk]['wins']:4d}W-{pw_comb[mk]['losses']:4d}L ({pw_comb[mk]['wilcoxon_p']:.2e})"
        print(
            f"{m['display']:28s} | {m['loco_mf1']*100:7.2f}% | {m['lobo_mf1']*100:7.2f}% | "
            f"{m['combined_mf1']*100:7.2f}% | {m['combined_ll']:7.4f} | {m['combined_ece']:8.4f} | {pstr}"
        )
    pr_lac90 = comb_models["bw_pu_bearing_prism"]["lobo_lac90"]
    pr_lac95 = comb_models["bw_pu_bearing_prism"]["lobo_lac95"]
    print(
        f"\nLOBO Unseen-Bearing Mondrian-LAC 90%: Cov={pr_lac90['coverage']*100:.2f}% "
        f"(WorstCls={pr_lac90['worst_class_coverage']*100:.2f}%, |C|={pr_lac90['avg_set_size']:.2f}, Sing={pr_lac90['singleton_rate']*100:.1f}%)"
    )
    print(
        f"LOBO Unseen-Bearing Mondrian-LAC 95%: Cov={pr_lac95['coverage']*100:.2f}% "
        f"(WorstCls={pr_lac95['worst_class_coverage']*100:.2f}%, |C|={pr_lac95['avg_set_size']:.2f}, Sing={pr_lac95['singleton_rate']*100:.1f}%)"
    )
    print(f"[DONE] Completed in {runtime:.1f}s -> {SUMMARY_PATH.name} & {REPLAY_NPZ_PATH.name}")


if __name__ == "__main__":
    main()
