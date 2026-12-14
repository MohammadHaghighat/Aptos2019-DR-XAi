"""
dr_utils.py - shared code for the APTOS 2019 diabetic-retinopathy project.

Used by all notebooks in notebooks/ (00_preprocess, 01_train, 02_evaluate, 03_xai).
On Kaggle, kaggle_runner.ipynb clones the repo and runs the notebooks with the
repo root as working directory, so `import dr_utils` works directly.

Tasks
-----
grade5    : 5-class grading (0-4), trained as 1-output regression, thresholds
            optimised on out-of-fold predictions for QWK.
dr_any    : binary, No DR (0) vs DR (1-4).
referable : binary, non-referable (0-1) vs referable DR (2-4).
"""
from __future__ import annotations

import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
IMG_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}
DEFAULT_THRESHOLDS = np.array([0.5, 1.5, 2.5, 3.5])

TASKS = {
    "grade5": {"kind": "regression", "positive_from": None, "main_metric": "qwk",
               "desc": "5-class grade (0-4)"},
    "dr_any": {"kind": "binary", "positive_from": 1, "main_metric": "auc",
               "desc": "No DR (0) vs DR (1-4)"},
    "referable": {"kind": "binary", "positive_from": 2, "main_metric": "auc",
                  "desc": "Non-referable (0-1) vs referable (2-4)"},
}

# timm names are tried in order (falls back if a pretrained tag is missing).
BACKBONES = {
    "effnet_b4": {"timm_names": ["tf_efficientnet_b4.ns_jft_in1k", "efficientnet_b4"],
                  "img_size": 380, "lr": 3e-4, "batch_size": 16},
    "convnext_tiny": {"timm_names": ["convnext_tiny.fb_in22k_ft_in1k_384",
                                     "convnext_tiny.fb_in22k_ft_in1k"],
                      "img_size": 384, "lr": 1e-4, "batch_size": 16},
    # 448 = 4 * 7 * 16 -> every Swin stage is divisible by the 7x7 window.
    "swin_tiny": {"timm_names": ["swin_tiny_patch4_window7_224.ms_in22k_ft_in1k",
                                 "swin_tiny_patch4_window7_224"],
                  "img_size": 448, "lr": 1e-4, "batch_size": 16},
}


def task_target(task: str, grades) -> np.ndarray:
    """Map APTOS grades (0-4) to the training target of a task."""
    grades = np.asarray(grades)
    if TASKS[task]["kind"] == "regression":
        return grades.astype(np.float32)
    return (grades >= TASKS[task]["positive_from"]).astype(np.float32)


# ----------------------------------------------------------------------------
# Misc helpers
# ----------------------------------------------------------------------------
def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def find_path(name: str, roots=("/kaggle/input", "/kaggle/working", ".")):
    """First file or directory called `name` under the given roots (or None)."""
    for root in roots:
        root = Path(root)
        if not root.exists():
            continue
        hits = sorted(root.rglob(name))
        if hits:
            return hits[0]
    return None


def find_all(pattern: str, roots=("/kaggle/input", "/kaggle/working")) -> list:
    out = []
    for root in roots:
        if Path(root).exists():
            out += sorted(Path(root).rglob(pattern))
    return out


def index_images(root) -> dict:
    """{lower-case file stem: path} for every image file under root."""
    return {p.stem.lower(): p for p in Path(root).rglob("*")
            if p.suffix.lower() in IMG_EXTS}


def attach_paths(df: pd.DataFrame, img_dir) -> pd.DataFrame:
    df = df.copy()
    df["path"] = [str(Path(img_dir) / f"{i}.png") for i in df["id_code"]]
    return df


def ckpt_name(backbone: str, task: str, fold: int) -> str:
    return f"{backbone}__{task}__fold{fold}.pt"


# ----------------------------------------------------------------------------
# Image preprocessing
# ----------------------------------------------------------------------------
def read_rgb(path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_to_fundus(img: np.ndarray, tol: int = 10) -> np.ndarray:
    """Remove the black border around the fundus."""
    mask = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) > tol
    rows, cols = np.where(mask.any(1))[0], np.where(mask.any(0))[0]
    if len(rows) < 10 or len(cols) < 10:  # almost black image: leave as is
        return img
    return img[rows[0]:rows[-1] + 1, cols[0]:cols[-1] + 1]


def pad_to_square(img: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    s = max(h, w)
    out = np.zeros((s, s, 3), img.dtype)
    y0, x0 = (s - h) // 2, (s - w) // 2
    out[y0:y0 + h, x0:x0 + w] = img
    return out


def preprocess_fundus(path, size: int = 512) -> np.ndarray:
    """Crop black border, pad to square, resize. Returns RGB uint8."""
    img = pad_to_square(crop_to_fundus(read_rgb(path)))
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


def fundus_mask(size: int, scale: float = 0.95) -> np.ndarray:
    m = np.zeros((size, size), np.uint8)
    cv2.circle(m, (size // 2, size // 2), int(size / 2 * scale), 1, -1)
    return m


def ben_graham(img: np.ndarray, sigma_frac: float = 1 / 30, mask_scale: float = 0.95) -> np.ndarray:
    """Ben Graham local-contrast normalisation (Kaggle DR 2015 winner)."""
    size = img.shape[0]
    blur = cv2.GaussianBlur(img, (0, 0), size * sigma_frac)
    out = cv2.addWeighted(img, 4, blur, -4, 128)
    m = fundus_mask(size, mask_scale)[..., None]
    return (out * m + 128 * (1 - m)).astype(np.uint8)


def dhash_bits(img: np.ndarray, hash_size: int = 16) -> np.ndarray:
    """Difference hash (hash_size**2 bits) used to detect duplicate images."""
    g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    g = cv2.resize(g, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def duplicate_groups(hashes: np.ndarray, max_dist: int = 6, chunk: int = 64) -> np.ndarray:
    """Connected components of images whose hashes differ in <= max_dist bits."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(hashes)
    rows, cols = [], []
    for s in range(0, n, chunk):
        d = (hashes[s:s + chunk, None, :] != hashes[None, :, :]).sum(-1)
        r, c = np.nonzero(d <= max_dist)
        rows.append(r + s)
        cols.append(c)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    g = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    return connected_components(g, directed=False)[1]


def make_splits(df: pd.DataFrame, label_col: str = "diagnosis", group_col: str = "group",
                n_folds: int = 5, test_splits: int = 7, seed: int = 42) -> pd.DataFrame:
    """Stratified + duplicate-grouped split.

    1/test_splits of the data (~14%) -> held-out test (split='test', fold=-1).
    The rest (split='dev') gets fold 0..n_folds-1.
    """
    from sklearn.model_selection import StratifiedGroupKFold

    df = df.reset_index(drop=True).copy()
    sgkf = StratifiedGroupKFold(n_splits=test_splits, shuffle=True, random_state=seed)
    _, test_idx = next(sgkf.split(df, df[label_col], df[group_col]))
    df["split"] = "dev"
    df.loc[test_idx, "split"] = "test"
    df["fold"] = -1
    dev = df[df.split == "dev"]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for f, (_, vi) in enumerate(sgkf.split(dev, dev[label_col], dev[group_col])):
        df.loc[dev.index[vi], "fold"] = f
    return df


# ----------------------------------------------------------------------------
# Dataset & augmentation
# ----------------------------------------------------------------------------
def get_transforms(img_size: int, train: bool):
    import albumentations as A

    if not train:
        return A.Compose([A.Resize(img_size, img_size)])
    return A.Compose([
        A.Resize(img_size, img_size),
        A.HorizontalFlip(p=0.5),
        A.VerticalFlip(p=0.5),
        A.Rotate(limit=180, border_mode=cv2.BORDER_CONSTANT, p=0.7),
        A.Affine(scale=(0.95, 1.10), translate_percent=(-0.03, 0.03), p=0.5),
        A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15, p=0.5),
    ])


def to_tensor(img: np.ndarray) -> torch.Tensor:
    x = (img.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


def load_model_input(path, img_size: int, ben: bool = True):
    """(tensor C,H,W ; display RGB uint8 without Ben filter) for one image."""
    rgb = cv2.resize(read_rgb(path), (img_size, img_size), interpolation=cv2.INTER_AREA)
    net = ben_graham(rgb) if ben else rgb
    return to_tensor(net), rgb


class FundusDataset(Dataset):
    """Augmentations run on the natural image (black background), then Ben Graham."""

    def __init__(self, paths, targets=None, img_size: int = 384, train: bool = False, ben: bool = True):
        self.paths = list(paths)
        self.targets = None if targets is None else np.asarray(targets, np.float32)
        self.tf = get_transforms(img_size, train)
        self.ben = ben

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = self.tf(image=read_rgb(self.paths[i]))["image"]
        if self.ben:
            img = ben_graham(img)
        y = 0.0 if self.targets is None else self.targets[i]
        return to_tensor(img), torch.tensor(y, dtype=torch.float32)


def make_sampler(grades, mode: str):
    """Oversample rare grades. mode: 'none' | 'sqrt' (1/sqrt(freq)) | 'balanced' (1/freq)."""
    if mode == "none":
        return None
    grades = np.asarray(grades).astype(int)
    counts = np.maximum(np.bincount(grades, minlength=5), 1).astype(float)
    w = 1 / np.sqrt(counts) if mode == "sqrt" else 1 / counts
    return WeightedRandomSampler(torch.as_tensor(w[grades], dtype=torch.double),
                                 num_samples=len(grades), replacement=True)


# ----------------------------------------------------------------------------
# Config & model
# ----------------------------------------------------------------------------
@dataclass
class TrainConfig:
    backbone: str = "effnet_b4"
    task: str = "grade5"
    img_size: int = 380
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-2
    epochs: int = 15
    warmup_epochs: float = 1.0
    patience: int = 5
    num_workers: int = 4
    ben_graham: bool = True
    sampler: str = "sqrt"
    drop_path: float = 0.1
    seed: int = 42
    amp: bool = True
    debug: bool = False

    @classmethod
    def make(cls, backbone: str, task: str, **overrides) -> "TrainConfig":
        b = BACKBONES[backbone]
        kw = dict(backbone=backbone, task=task, img_size=b["img_size"],
                  batch_size=b["batch_size"], lr=b["lr"],
                  sampler="sqrt" if TASKS[task]["kind"] == "regression" else "none")
        kw.update(overrides)
        return cls(**kw)


def build_model(backbone: str, img_size: int, pretrained: bool = True, drop_path: float = 0.1):
    import timm

    kw = dict(num_classes=1, drop_path_rate=drop_path)
    if backbone.startswith("swin"):
        kw["img_size"] = img_size
    last_err = None
    for name in BACKBONES[backbone]["timm_names"]:
        try:
            return timm.create_model(name, pretrained=pretrained, **kw)
        except Exception as e:  # missing pretrained tag / no internet for that tag
            print(f"[build_model] could not create {name}: {e}")
            last_err = e
    raise last_err


def load_model(ckpt_path, device=None):
    """Returns (model in eval mode, TrainConfig, checkpoint dict)."""
    device = device or get_device()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    cfg = TrainConfig(**ck["cfg"])
    model = build_model(cfg.backbone, cfg.img_size, pretrained=False, drop_path=0.0)
    model.load_state_dict(ck["state_dict"])
    return model.to(device).eval(), cfg, ck


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(np.asarray(x, float), -50, 50)))


def to_grade(pred, thresholds=DEFAULT_THRESHOLDS) -> np.ndarray:
    return np.digitize(np.asarray(pred, float), np.sort(np.asarray(thresholds, float))).astype(int)


def qwk(y, yhat) -> float:
    return cohen_kappa_score(y, yhat, weights="quadratic")


def optimize_thresholds(pred, y, init=DEFAULT_THRESHOLDS) -> np.ndarray:
    """Nelder-Mead search for the grade cut-offs that maximise QWK."""
    from scipy.optimize import minimize

    y = np.asarray(y).astype(int)
    loss = lambda t: -qwk(y, to_grade(pred, t))
    res = minimize(loss, np.asarray(init, float), method="Nelder-Mead",
                   options=dict(maxiter=3000, xatol=1e-3, fatol=1e-6))
    t = np.sort(res.x)
    return t if -loss(t) >= -loss(init) else np.asarray(init, float)


def safe_auc(y, score) -> float:
    return roc_auc_score(y, score) if len(np.unique(y)) == 2 else float("nan")


def grade5_metrics(y, yhat) -> dict:
    y, yhat = np.asarray(y).astype(int), np.asarray(yhat).astype(int)
    m = {"acc": accuracy_score(y, yhat), "qwk": qwk(y, yhat),
         "macro_f1": f1_score(y, yhat, labels=list(range(5)), average="macro", zero_division=0)}
    rec = recall_score(y, yhat, labels=list(range(5)), average=None, zero_division=0)
    m.update({f"recall_{k}": r for k, r in enumerate(rec)})
    return m


def binary_metrics(y, prob, thr: float = 0.5) -> dict:
    y = np.asarray(y).astype(int)
    yhat = (np.asarray(prob) >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return {"acc": (tp + tn) / len(y), "auc": safe_auc(y, prob),
            "sens": tp / max(tp + fn, 1), "spec": tn / max(tn + fp, 1),
            "precision": tp / max(tp + fp, 1), "f1": f1_score(y, yhat, zero_division=0)}


def task_labels(task, grades) -> np.ndarray:
    """Ground-truth hard labels for a task (grade or 0/1)."""
    return task_target(task, grades).astype(int)


def task_hard_preds(task, preds, thresholds=None) -> np.ndarray:
    if TASKS[task]["kind"] == "regression":
        return to_grade(preds, DEFAULT_THRESHOLDS if thresholds is None else thresholds)
    return (sigmoid(preds) >= 0.5).astype(int)


def task_metrics(task, grades, preds, thresholds=None) -> dict:
    """Metrics of raw model outputs `preds` (regression value or logit)."""
    if TASKS[task]["kind"] == "regression":
        return grade5_metrics(grades, task_hard_preds(task, preds, thresholds))
    return binary_metrics(task_labels(task, grades), sigmoid(preds))


# ----------------------------------------------------------------------------
# Training / inference
# ----------------------------------------------------------------------------
def make_loader(paths, targets, cfg: TrainConfig, train: bool, sampler=None, batch_size=None):
    ds = FundusDataset(paths, targets, cfg.img_size, train=train, ben=cfg.ben_graham)
    return DataLoader(ds, batch_size=batch_size or cfg.batch_size,
                      shuffle=train and sampler is None, sampler=sampler,
                      num_workers=cfg.num_workers, pin_memory=True, drop_last=train)


@torch.no_grad()
def predict(model, loader, device=None, tta: bool = False, amp: bool = True) -> np.ndarray:
    """Raw outputs (regression value / logit); tta = average with horizontal flip."""
    device = device or next(model.parameters()).device
    model.eval()
    outs = []
    use_amp = amp and device.type == "cuda"
    for x, _ in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            o = model(x).float().squeeze(1)
            if tta:
                o = (o + model(torch.flip(x, dims=[3])).float().squeeze(1)) / 2
        outs.append(o.cpu())
    return torch.cat(outs).numpy() if outs else np.empty(0, dtype=np.float32)


def predict_paths(model, cfg: TrainConfig, paths, device=None, tta=True, batch_size=32) -> np.ndarray:
    loader = make_loader(paths, None, cfg, train=False, batch_size=batch_size)
    return predict(model, loader, device, tta=tta, amp=cfg.amp)


def train_fold(cfg: TrainConfig, df: pd.DataFrame, fold: int, out_dir, device=None, log=print):
    """Train one fold; saves best checkpoint; returns (oof DataFrame, history list).

    df needs columns: id_code, diagnosis, split, fold, path.
    """
    seed_everything(cfg.seed + fold)
    device = device or get_device()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev = df[df.split == "dev"]
    trn = dev[dev.fold != fold].reset_index(drop=True)
    val = dev[dev.fold == fold].reset_index(drop=True)
    if cfg.debug:
        trn = trn.sample(min(64, len(trn)), random_state=0).reset_index(drop=True)
        val = val.sample(min(32, len(val)), random_state=0).reset_index(drop=True)

    trn_loader = make_loader(trn.path, task_target(cfg.task, trn.diagnosis), cfg, train=True,
                             sampler=make_sampler(trn.diagnosis, cfg.sampler))
    val_loader = make_loader(val.path, task_target(cfg.task, val.diagnosis), cfg, train=False,
                             batch_size=cfg.batch_size * 2)

    model = build_model(cfg.backbone, cfg.img_size, pretrained=True, drop_path=cfg.drop_path).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * len(trn_loader)
    warm = max(1, int(cfg.warmup_epochs * len(trn_loader)))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    use_amp = cfg.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    crit = nn.SmoothL1Loss() if TASKS[cfg.task]["kind"] == "regression" else nn.BCEWithLogitsLoss()
    metric = TASKS[cfg.task]["main_metric"]

    ckpt = out_dir / ckpt_name(cfg.backbone, cfg.task, fold)
    best, best_preds, bad, history = -np.inf, None, 0, []
    for ep in range(cfg.epochs):
        model.train()
        t0, tot_loss, n = time.time(), 0.0, 0
        for x, y in trn_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(x).squeeze(1)
            loss = crit(out.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            if scaler.get_scale() >= scale:   # optimizer really stepped (no fp16 overflow skip)
                sched.step()
            tot_loss += loss.item() * len(x)
            n += len(x)

        preds = predict(model, val_loader, device, amp=cfg.amp)
        m = task_metrics(cfg.task, val.diagnosis, preds)
        score = np.nan_to_num(m[metric], nan=-1.0)
        history.append({"epoch": ep + 1, "train_loss": tot_loss / max(n, 1), **m,
                        "time_s": time.time() - t0})
        log(f"[{cfg.backbone}|{cfg.task}|fold{fold}] ep {ep + 1}/{cfg.epochs} "
            f"loss {tot_loss / max(n, 1):.4f}  val {metric} {m[metric]:.4f}  "
            f"acc {m['acc']:.4f}  ({time.time() - t0:.0f}s)")
        if score > best:
            best, best_preds, bad = score, preds, 0
            torch.save({"state_dict": model.state_dict(), "cfg": asdict(cfg),
                        "fold": fold, "score": float(best), "epoch": ep + 1}, ckpt)
        else:
            bad += 1
            if bad >= cfg.patience and ep + 1 < cfg.epochs:
                log(f"early stop at epoch {ep + 1}")
                break

    oof = val[["id_code", "diagnosis", "fold"]].copy()
    oof["pred"] = best_preds
    del model, opt
    torch.cuda.empty_cache()
    return oof, history


def test_run(ckpt_path, test_df: pd.DataFrame, oof: pd.DataFrame = None, device=None, tta: bool = True):
    """Evaluate one trained fold model (best epoch) on the held-out test set.

    For grade5 the thresholds are tuned on that fold's validation predictions (`oof`),
    never on test. Returns (row dict, raw test predictions).
    """
    model, cfg, ck = load_model(ckpt_path, device)
    preds = predict_paths(model, cfg, test_df.path, device, tta=tta)
    del model
    torch.cuda.empty_cache()
    thr = None
    if TASKS[cfg.task]["kind"] == "regression" and oof is not None:
        thr = optimize_thresholds(oof.pred, oof.diagnosis)
    row = {"backbone": cfg.backbone, "task": cfg.task, "fold": ck["fold"], "best_epoch": ck.get("epoch"),
           "val_" + TASKS[cfg.task]["main_metric"]: ck.get("score"),
           **{f"test_{k}": v for k, v in task_metrics(cfg.task, test_df.diagnosis, preds, thr).items()
              if not k.startswith("recall_")}}
    if thr is not None:
        row["thresholds"] = [round(float(t), 3) for t in thr]
    return row, preds


def format_test_row(row: dict) -> str:
    keys = ["test_qwk", "test_acc", "test_macro_f1"] if row["task"] == "grade5" else \
        ["test_auc", "test_acc", "test_sens", "test_spec", "test_f1"]
    vals = "  ".join(f"{k[5:]} {row[k]:.4f}" for k in keys)
    return f"[TEST] {row['backbone']}|{row['task']}|fold{row['fold']} (best ep {row['best_epoch']}): {vals}"


# ----------------------------------------------------------------------------
# XAI helpers (pytorch-grad-cam)
# ----------------------------------------------------------------------------
def cam_target_layers(model, backbone: str) -> list:
    if backbone.startswith("effnet"):
        return [model.bn2]           # last conv block (post BN + act)
    if backbone.startswith("convnext"):
        return [model.stages[-1]]
    if backbone.startswith("swin"):
        return [model.layers[-1]]
    raise ValueError(backbone)


def cam_reshape_transform(backbone: str):
    """Swin outputs tokens (B,H,W,C) or (B,L,C); CAM needs (B,C,H,W)."""
    if not backbone.startswith("swin"):
        return None

    def _reshape(t):
        if t.ndim == 4:
            return t.permute(0, 3, 1, 2)
        b, n, c = t.shape
        s = int(round(n ** 0.5))
        return t.reshape(b, s, s, c).permute(0, 3, 1, 2)

    return _reshape
