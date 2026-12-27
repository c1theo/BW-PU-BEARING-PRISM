"""RTX 4060 MultiBand-OrderEnvelope-SE-ResNet, Vanilla-1D-CNN & Conformal Metrics for PU Bearing."""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, log_loss


class SEBlock1d(nn.Module):
    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()
        hid = max(channels // reduction, 8)
        self.fc1 = nn.Linear(channels, hid)
        self.fc2 = nn.Linear(hid, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = x.mean(dim=-1)
        s = torch.sigmoid(self.fc2(F.silu(self.fc1(s)))).unsqueeze(-1)
        return x * s


class ResSEBlock1d(nn.Module):
    def __init__(self, c_in: int, c_out: int, kernel_size: int = 5, stride: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(c_in, c_out, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(c_out)
        self.conv2 = nn.Conv1d(c_out, c_out, kernel_size, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(c_out)
        self.se = SEBlock1d(c_out)
        self.drop = nn.Dropout(dropout)
        self.skip = (
            nn.Sequential(nn.Conv1d(c_in, c_out, 1, stride=stride, bias=False), nn.BatchNorm1d(c_out))
            if (c_in != c_out or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.gelu(h + self.skip(x))


class MultiBandOrderSEResNet(nn.Module):
    """Multi-scale 8-channel order-envelope SE-ResNet for bearing fault diagnosis."""

    def __init__(self, in_ch: int = 8, n_classes: int = 3):
        super().__init__()
        self.stem3 = nn.Conv1d(in_ch, 24, kernel_size=3, padding=1, bias=False)
        self.stem7 = nn.Conv1d(in_ch, 24, kernel_size=7, padding=3, bias=False)
        self.bn0 = nn.BatchNorm1d(48)
        self.b1 = ResSEBlock1d(48, 64, kernel_size=5, stride=2, dropout=0.15)
        self.b2 = ResSEBlock1d(64, 96, kernel_size=5, stride=2, dropout=0.15)
        self.b3 = ResSEBlock1d(96, 128, kernel_size=3, stride=2, dropout=0.20)
        self.head = nn.Sequential(
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(64, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn0(torch.cat([self.stem3(x), self.stem7(x)], dim=1)))
        h = self.b1(h)
        h = self.b2(h)
        h = self.b3(h)
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(feat)


class VanillaTimeCNN1D(nn.Module):
    """Raw time-domain 1D-CNN baseline operating on downsampled 3-ch raw waveforms."""

    def __init__(self, in_ch: int = 3, n_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=15, stride=4, padding=7),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Conv1d(32, 64, kernel_size=9, stride=4, padding=4),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Conv1d(64, 96, kernel_size=5, stride=4, padding=2),
            nn.BatchNorm1d(96),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.fc = nn.Linear(96, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.net(x).squeeze(-1)
        return self.fc(h)


def train_predict_resnet(
    T_tr: np.ndarray,
    y_tr: np.ndarray,
    T_te: np.ndarray,
    device: torch.device,
    seed: int = 42,
    epochs: int = 28,
    batch_size: int = 256,
    is_vanilla: bool = False,
    use_adabn: bool = False,
) -> np.ndarray:
    """Strictly train-fitted GPU-resident training & inference (zero target labels!).

    When use_adabn=True (for cross-operating-condition shift), updates BatchNorm
    running mean/variance strictly on unlabeled target stream Xte (ZERO labels!).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # Fit channel normalization strictly on T_tr (or per-domain unlabeled Xte when use_adabn=True)
    mu = T_tr.mean(axis=(0, 2), keepdims=True)
    sd = T_tr.std(axis=(0, 2), keepdims=True) + 1e-6
    Xtr = torch.from_numpy(((T_tr - mu) / sd).astype(np.float32)).to(device)
    Ytr = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    if use_adabn:
        mu_te = T_te.mean(axis=(0, 2), keepdims=True)
        sd_te = T_te.std(axis=(0, 2), keepdims=True) + 1e-6
        Xte = torch.from_numpy(((T_te - mu_te) / sd_te).astype(np.float32)).to(device)
    else:
        Xte = torch.from_numpy(((T_te - mu) / sd).astype(np.float32)).to(device)

    model = (
        VanillaTimeCNN1D(in_ch=T_tr.shape[1], n_classes=3)
        if is_vanilla
        else MultiBandOrderSEResNet(in_ch=T_tr.shape[1], n_classes=3)
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=4.0e-3, weight_decay=2.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    n = len(Xtr)

    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, device=device)
        for st in range(0, n, batch_size):
            idx = perm[st : st + batch_size]
            xb = Xtr[idx]
            yb = Ytr[idx]
            if not is_vanilla and ep < epochs - 5:
                xb = xb * (1.0 + 0.06 * torch.randn(xb.size(0), xb.size(1), 1, device=device))
                xb = xb + 0.06 * torch.randn_like(xb)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, label_smoothing=0.04)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

    if use_adabn:
        # Exact zero-label Adaptive BatchNorm pass (cumulative stats over unlabeled Xte)
        model.eval()
        for m in model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.reset_running_stats()
                m.momentum = None
                m.train()
        with torch.no_grad():
            _ = model(Xte)

    model.eval()
    with torch.no_grad():
        probs = F.softmax(model(Xte), dim=-1).cpu().numpy().astype(np.float64)
    return np.clip(probs, 1e-7, 1.0 - 1e-7)


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Standard 15-bin Expected Calibration Error (ECE)."""
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    acc = (pred == y_true).astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        if i == 0:
            m = (conf >= edges[i]) & (conf <= edges[i + 1])
        else:
            m = (conf > edges[i]) & (conf <= edges[i + 1])
        if np.any(m):
            ece += (float(m.sum()) / float(n)) * abs(float(acc[m].mean()) - float(conf[m].mean()))
    return float(ece)


def evaluate_probs(y_true: np.ndarray, probs: np.ndarray) -> dict:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    p = p / p.sum(axis=1, keepdims=True)
    yp = np.argmax(p, axis=1)
    return {
        "macro_f1": float(f1_score(y_true, yp, average="macro")),
        "accuracy": float(accuracy_score(y_true, yp)),
        "log_loss": float(log_loss(y_true, p, labels=[0, 1, 2])),
        "ece": compute_ece(y_true, p, n_bins=15),
    }


def mondrian_lac_evaluate(
    y_cal: np.ndarray,
    p_cal: np.ndarray,
    y_te: np.ndarray,
    p_te: np.ndarray,
    alpha: float = 0.10,
) -> dict:
    """Source-calibrated Top-1-Guarded Mondrian Least Ambiguous Set-Valued Classifier (LAC)."""
    n_cls = p_cal.shape[1]
    q_cls = np.zeros(n_cls, dtype=np.float64)
    for c in range(n_cls):
        m = (y_cal == c)
        scores = 1.0 - p_cal[m, c]
        nc = len(scores)
        k = min(max(int(np.ceil((nc + 1) * (1.0 - alpha))), 1), nc)
        q_cls[c] = float(np.sort(scores)[k - 1])

    # Prediction set C(x) = {c : 1 - p_te[i, c] <= q_cls[c]}, top-1 guarded (never empty!)
    in_set = (1.0 - p_te) <= q_cls[None, :]
    top1 = np.argmax(p_te, axis=1)
    for i in range(len(y_te)):
        if not np.any(in_set[i]):
            in_set[i, top1[i]] = True

    covered = in_set[np.arange(len(y_te)), y_te]
    sizes = in_set.sum(axis=1)
    singletons = (sizes == 1)
    sing_acc = float(covered[singletons].mean()) if np.any(singletons) else 0.0
    worst_cls_cov = min(float(covered[y_te == c].mean()) for c in range(n_cls))
    return {
        "coverage": float(covered.mean()),
        "worst_class_coverage": float(worst_cls_cov),
        "avg_set_size": float(sizes.mean()),
        "singleton_rate": float(singletons.mean()),
        "singleton_acc": float(sing_acc),
    }
