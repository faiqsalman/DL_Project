"""Condition-specific COCO-style evaluation with bootstrap confidence intervals.

Design
------
* Predict once per (model, split) at conf=0.001 -> `Dets`.
* `build_eval` does COCO greedy matching per image (IoU 0.50:0.05:0.95, crowd boxes
  ignored) and stores per-detection TP / ignore flags.  Matching is image-local, so
  it never has to be repeated.
* `average_precision(ev, w)` turns those flags into 101-point interpolated AP using
  per-image integer weights `w` (0/1 selects a condition group, bootstrap counts
  resample images) - no re-matching and no re-sorting needed.
* The same bootstrap resamples are applied to every model, so differences between
  models get paired confidence intervals.

Results agree with pycocotools (see tests/test_logic.py).
"""
from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CLASSES, GROUPS, IOU_THRS, NC, NT

REC_THRS = np.linspace(0.0, 1.0, 101)
SIZE_BINS = {"small": (0, 32 ** 2), "medium": (32 ** 2, 96 ** 2), "large": (96 ** 2, 1e12)}  # px^2, original resolution


# ----------------------------------------------------------------------------- containers
@dataclass
class GT:
    names: list
    wh: np.ndarray       # (n_img, 2) original width, height
    img: np.ndarray      # (G,) image index (sorted ascending)
    cls: np.ndarray
    box: np.ndarray      # (G, 4) xyxy in original pixels
    crowd: np.ndarray


@dataclass
class Dets:
    img: np.ndarray
    cls: np.ndarray
    conf: np.ndarray
    box: np.ndarray      # (D, 4) xyxy, NORMALISED to [0, 1]


@dataclass
class EvalData:
    n_img: int
    det_img: np.ndarray  # detections sorted by (class, -conf)
    det_cls: np.ndarray
    det_conf: np.ndarray
    det_tp: np.ndarray   # (D, NT) matched to a non-crowd GT
    det_ign: np.ndarray  # (D, NT) matched to a crowd GT (ignored) or beyond max_dets
    cls_ptr: np.ndarray  # (NC+1,) start offsets of each class in the sorted arrays
    gt_img: np.ndarray
    gt_cls: np.ndarray
    gt_crowd: np.ndarray
    gt_area: np.ndarray
    gt_match_conf: np.ndarray  # confidence of the det matched at IoU 0.5 (-1 = missed)

    def subset(self, img_idx):
        """Restrict to the given image indices (re-indexed 0..len-1 in that order)."""
        img_idx = np.asarray(img_idx)
        remap = np.full(self.n_img, -1, dtype=np.int64)
        remap[img_idx] = np.arange(len(img_idx))
        dm = remap[self.det_img] >= 0
        gm = remap[self.gt_img] >= 0
        det_cls = self.det_cls[dm]
        return EvalData(
            n_img=len(img_idx), det_img=remap[self.det_img[dm]], det_cls=det_cls, det_conf=self.det_conf[dm],
            det_tp=self.det_tp[dm], det_ign=self.det_ign[dm], cls_ptr=np.searchsorted(det_cls, np.arange(NC + 1)),
            gt_img=remap[self.gt_img[gm]], gt_cls=self.gt_cls[gm], gt_crowd=self.gt_crowd[gm],
            gt_area=self.gt_area[gm], gt_match_conf=self.gt_match_conf[gm],
        )


# ----------------------------------------------------------------------------- ground truth
def load_gt(gt_json, names) -> GT:
    gts = json.load(open(gt_json)) if not isinstance(gt_json, dict) else gt_json
    imgs, cls, box, crowd, wh = [], [], [], [], []
    for i, n in enumerate(names):
        g = gts[n]
        w, h = g["w"], g["h"]
        wh.append((w, h))
        for c, x1, y1, x2, y2, cr in g["boxes"]:
            imgs.append(i); cls.append(int(c)); crowd.append(bool(cr))
            box.append((x1 * w, y1 * h, x2 * w, y2 * h))
    return GT(list(names), np.array(wh, dtype=np.float64), np.array(imgs, dtype=np.int64), np.array(cls, dtype=np.int64),
              np.array(box, dtype=np.float64).reshape(-1, 4), np.array(crowd, dtype=bool))


# ----------------------------------------------------------------------------- prediction
def _half_kw(half):
    """Ultralytics >= 8.4 deprecates `half` (warning on every call), so only pass it when asked for.
    Default is FP32 everywhere: identical numerics and timing conditions for every model."""
    return {"half": True} if half else {}


def predict(weights, img_paths, imgsz=640, conf=0.001, iou=0.6, max_det=100, batch=32, half=False) -> Dets:
    """Run a YOLO checkpoint over images (in the given order) and collect detections."""
    from ultralytics import YOLO
    model = YOLO(str(weights))
    I, C, S, B = [], [], [], []
    img_paths = [str(p) for p in img_paths]
    try:
        from tqdm import tqdm
        bar = tqdm(total=len(img_paths), desc="predict")
    except ImportError:
        bar = None
    for s in range(0, len(img_paths), 512):
        chunk = img_paths[s:s + 512]
        for k, r in enumerate(model.predict(chunk, imgsz=imgsz, conf=conf, iou=iou, max_det=max_det, batch=batch,
                                            verbose=False, stream=True, **_half_kw(half))):
            b = r.boxes
            if b is not None and len(b):
                n = len(b)
                I.append(np.full(n, s + k, dtype=np.int64)); C.append(b.cls.cpu().numpy().astype(np.int64))
                S.append(b.conf.cpu().numpy().astype(np.float32)); B.append(b.xyxyn.cpu().numpy().astype(np.float32))
            if bar:
                bar.update(1)
    if bar:
        bar.close()
    cat = lambda L, shape, dt: np.concatenate(L) if L else np.zeros(shape, dtype=dt)
    return Dets(cat(I, (0,), np.int64), cat(C, (0,), np.int64), cat(S, (0,), np.float32), cat(B, (0, 4), np.float32))


# ----------------------------------------------------------------------------- matching
def _iou(det, gt, crowd):
    ix1 = np.maximum(det[:, None, 0], gt[None, :, 0]); iy1 = np.maximum(det[:, None, 1], gt[None, :, 1])
    ix2 = np.minimum(det[:, None, 2], gt[None, :, 2]); iy2 = np.minimum(det[:, None, 3], gt[None, :, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    ad = (det[:, 2] - det[:, 0]) * (det[:, 3] - det[:, 1])
    ag = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    union = np.where(crowd[None, :], ad[:, None], ad[:, None] + ag[None, :] - inter)  # crowd: IoU = inter / area(det)
    return inter / np.maximum(union, 1e-12)


def build_eval(dets: Dets, gt: GT, max_dets=100) -> EvalData:
    n = len(gt.names)
    do = np.argsort(dets.img, kind="stable")
    d_img, d_cls, d_conf = dets.img[do], dets.cls[do], dets.conf[do]
    d_box = dets.box[do].astype(np.float64)
    d_ptr = np.searchsorted(d_img, np.arange(n + 1))
    g_ptr = np.searchsorted(gt.img, np.arange(n + 1))
    D = len(d_img)
    tp = np.zeros((D, NT), dtype=bool)
    ign = np.zeros((D, NT), dtype=bool)
    gmc = np.full(len(gt.img), -1.0, dtype=np.float32)
    for i in range(n):
        ds, de, gs, ge = d_ptr[i], d_ptr[i + 1], g_ptr[i], g_ptr[i + 1]
        if de == ds:
            continue
        w, h = gt.wh[i]
        dc, dcf = d_cls[ds:de], d_conf[ds:de]
        db = d_box[ds:de] * np.array([w, h, w, h])
        gc, gb, gcr = gt.cls[gs:ge], gt.box[gs:ge], gt.crowd[gs:ge]
        for c in np.unique(dc):
            di_all = np.nonzero(dc == c)[0]
            di_all = di_all[np.argsort(-dcf[di_all], kind="stable")]
            di, dropped = di_all[:max_dets], di_all[max_dets:]
            if len(dropped):
                ign[ds + dropped, :] = True
            gi = np.nonzero(gc == c)[0]
            if len(gi) == 0:
                continue  # every detection of this class in this image is a false positive
            gi = gi[np.argsort(gcr[gi], kind="stable")]  # non-crowd first (COCO order)
            crowd = gcr[gi]
            noncrowd = ~crowd
            iou = _iou(db[di], gb[gi], crowd)
            for t, thr in enumerate(IOU_THRS):
                thr_ = min(thr, 1 - 1e-10)
                matched = np.zeros(len(gi), dtype=bool)
                for k, d in enumerate(di):
                    row = iou[k]
                    cand = noncrowd & ~matched & (row >= thr_)
                    if cand.any():
                        m = int(np.argmax(np.where(cand, row, -1.0)))
                        matched[m] = True
                        tp[ds + d, t] = True
                        if t == 0:
                            gmc[gs + gi[m]] = dcf[d]
                    elif crowd.any() and (crowd & (row >= thr_)).any():
                        ign[ds + d, t] = True
    o = np.lexsort((-d_conf, d_cls))  # by class, then confidence descending
    d_cls_s = d_cls[o]
    area = (gt.box[:, 2] - gt.box[:, 0]) * (gt.box[:, 3] - gt.box[:, 1])
    return EvalData(
        n_img=n, det_img=d_img[o], det_cls=d_cls_s, det_conf=d_conf[o], det_tp=tp[o], det_ign=ign[o],
        cls_ptr=np.searchsorted(d_cls_s, np.arange(NC + 1)), gt_img=gt.img, gt_cls=gt.cls, gt_crowd=gt.crowd,
        gt_area=area, gt_match_conf=gmc,
    )


# ----------------------------------------------------------------------------- AP / mAP
def average_precision(ev: EvalData, w) -> np.ndarray:
    """(NC, NT) array of AP with image weights w; NaN for classes without GT."""
    w = np.asarray(w, dtype=np.float64)
    ap = np.full((NC, NT), np.nan)
    npig = np.bincount(ev.gt_cls, weights=w[ev.gt_img] * (~ev.gt_crowd), minlength=NC)
    for c in range(NC):
        if npig[c] <= 0:
            continue
        s, e = ev.cls_ptr[c], ev.cls_ptr[c + 1]
        if e == s:
            ap[c] = 0.0
            continue
        wd = w[ev.det_img[s:e]][:, None]
        tp, valid = ev.det_tp[s:e], ~ev.det_ign[s:e]
        ctp = np.cumsum(wd * (tp & valid), axis=0)
        cfp = np.cumsum(wd * (~tp & valid), axis=0)
        rc = ctp / npig[c]
        pr = ctp / np.maximum(ctp + cfp, 1e-12)
        for t in range(NT):
            p = np.maximum.accumulate(pr[::-1, t])[::-1]  # precision envelope
            idx = np.searchsorted(rc[:, t], REC_THRS, side="left")
            ok = idx < len(p)
            q = np.zeros(len(REC_THRS))
            q[ok] = p[idx[ok]]
            ap[c, t] = q.mean()
    return ap


def _nanmean(x):
    return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")


def map_pair(ev, w):
    """(mAP@[.5:.95], mAP@.5)."""
    ap = average_precision(ev, w)
    return _nanmean(ap), _nanmean(ap[:, 0])


def bootstrap(evs: dict, img_idx, B=200, seed=0) -> dict:
    """Image-level bootstrap.  evs: {run name: EvalData}.  Returns {name: (B, 2) array of
    (mAP50-95, mAP50)}.  All models see the SAME resamples (paired)."""
    img_idx = np.asarray(img_idx)
    subs = {k: ev.subset(img_idx) for k, ev in evs.items()}
    n = len(img_idx)
    rng = np.random.default_rng(seed)
    out = {k: np.zeros((B, 2)) for k in evs}
    for b in range(B):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(np.float64)
        for k, sub in subs.items():
            out[k][b] = map_pair(sub, w)
    return out


def ci(arr, level=95):
    lo, hi = np.percentile(arr, [(100 - level) / 2, 100 - (100 - level) / 2])
    return float(lo), float(hi)


# ----------------------------------------------------------------------------- precision / recall, errors
def precision_recall(ev: EvalData, w, conf_thr, iou_idx=0) -> pd.DataFrame:
    """Per-class precision / recall at a confidence threshold and IoU = IOU_THRS[iou_idx]."""
    w = np.asarray(w, dtype=np.float64)
    sel = (ev.det_conf >= conf_thr) & ~ev.det_ign[:, iou_idx]
    wd = w[ev.det_img]
    tp_f = ev.det_tp[:, iou_idx]
    tp = np.bincount(ev.det_cls[sel & tp_f], weights=wd[sel & tp_f], minlength=NC)
    fp = np.bincount(ev.det_cls[sel & ~tp_f], weights=wd[sel & ~tp_f], minlength=NC)
    npig = np.bincount(ev.gt_cls, weights=w[ev.gt_img] * (~ev.gt_crowd), minlength=NC)
    with np.errstate(divide="ignore", invalid="ignore"):
        P = np.where(tp + fp > 0, tp / (tp + fp), np.nan)
        R = np.where(npig > 0, tp / npig, np.nan)
    return pd.DataFrame(dict(cls=CLASSES, n_gt=npig, tp=tp, fp=fp, precision=P, recall=R)).set_index("cls")


def best_f1_conf(ev: EvalData, w=None, grid=None) -> float:
    """Confidence threshold with the best mean-over-classes F1 (choose it on the held-out VAL split)."""
    w = np.ones(ev.n_img) if w is None else w
    grid = np.linspace(0.05, 0.95, 19) if grid is None else grid
    best, best_f1 = grid[0], -1.0
    for thr in grid:
        d = precision_recall(ev, w, thr)
        f1 = (2 * d.precision * d.recall / (d.precision + d.recall)).fillna(0)[d.n_gt > 0].mean()
        if f1 > best_f1:
            best, best_f1 = float(thr), float(f1)
    return best


def recall_by_size(ev: EvalData, w, conf_thr) -> pd.DataFrame:
    """Recall of ground-truth boxes (IoU 0.5) by object size - where do the misses come from?"""
    w = np.asarray(w, dtype=np.float64)
    keep = ~ev.gt_crowd
    rows = []
    for name, (lo, hi) in SIZE_BINS.items():
        m = keep & (ev.gt_area >= lo) & (ev.gt_area < hi)
        wt = w[ev.gt_img[m]]
        hit = wt * (ev.gt_match_conf[m] >= conf_thr)
        rows.append(dict(size=name, n_gt=wt.sum(), recall=hit.sum() / wt.sum() if wt.sum() else np.nan))
    return pd.DataFrame(rows).set_index("size")


# ----------------------------------------------------------------------------- tables
def group_indices(meta_split: pd.DataFrame) -> dict:
    """{'all': all images, 'clear': idx, ...} for a metadata frame that is in image order."""
    g = meta_split["group"].to_numpy()
    out = {"all": np.arange(len(g))}
    for name in GROUPS:
        out[name] = np.nonzero(g == name)[0]
    return out


def group_table(evs: dict, meta_split: pd.DataFrame) -> pd.DataFrame:
    """Point estimates: rows = run, columns = (group, metric)."""
    idx = group_indices(meta_split)
    rows = {}
    for run, ev in evs.items():
        r = {}
        for g, ii in idx.items():
            if len(ii) == 0:
                continue
            m, m50 = map_pair(ev.subset(ii), np.ones(len(ii)))
            r[(g, "mAP50-95")], r[(g, "mAP50")] = m, m50
        rows[run] = r
    df = pd.DataFrame(rows).T
    df.columns = pd.MultiIndex.from_tuples(df.columns)
    return df


def per_class_table(ev: EvalData, img_idx=None) -> pd.DataFrame:
    sub = ev if img_idx is None else ev.subset(img_idx)
    ap = average_precision(sub, np.ones(sub.n_img))
    return pd.DataFrame({"AP50-95": np.nanmean(ap, axis=1), "AP50": ap[:, 0]}, index=CLASSES)


# ----------------------------------------------------------------------------- orchestration
def evaluate_run(run_dir, data_root, split="test", weights="best.pt", imgsz=640, force=False, **predict_kw):
    """Predict + match one run on 'val' (held-out) or 'test'; cached as eval_<split>.pkl in the run folder.
    The TEST split is refused until <runs_dir>/PROTOCOL_FROZEN exists."""
    run_dir, data_root = Path(run_dir), Path(data_root)
    if split == "test" and not (run_dir.parent / "PROTOCOL_FROZEN").exists():
        raise RuntimeError("Test set is locked: create <runs_dir>/PROTOCOL_FROZEN once every design choice is final.")
    cache = run_dir / f"eval_{split}.pkl"
    if cache.exists() and not force:
        return pickle.load(open(cache, "rb"))
    meta = pd.read_csv(data_root / "meta" / "metadata.csv")
    ms = meta[meta["split"] == split].sort_values("name").reset_index(drop=True)
    sub = "test" if split == "test" else "pool"
    paths = [(data_root / "images" / sub / n).as_posix() for n in ms["name"]]
    dets = predict(run_dir / "weights" / weights, paths, imgsz=imgsz, **predict_kw)
    ev = build_eval(dets, load_gt(data_root / "meta" / "gt.json", ms["name"].tolist()))
    pickle.dump(ev, open(cache, "wb"))
    return ev


def split_meta(data_root, split) -> pd.DataFrame:
    meta = pd.read_csv(Path(data_root) / "meta" / "metadata.csv")
    return meta[meta["split"] == split].sort_values("name").reset_index(drop=True)


def time_model(weights, img_paths, n=300, warmup=30, imgsz=640, conf=0.25, half=False) -> dict:
    """Warmed-up single-image latency (ms, FP32 unless half=True) + parameter count + checkpoint size."""
    import torch
    from ultralytics import YOLO
    model = YOLO(str(weights))
    paths = [str(p) for p in img_paths][: n + warmup]
    sp = []
    for k, p in enumerate(paths):
        r = model.predict(p, imgsz=imgsz, conf=conf, verbose=False, batch=1, **_half_kw(half))[0]
        if k >= warmup:
            sp.append([r.speed["preprocess"], r.speed["inference"], r.speed["postprocess"]])
    sp = np.array(sp)
    return dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        preprocess_ms=sp[:, 0].mean(), inference_ms=sp[:, 1].mean(), postprocess_ms=sp[:, 2].mean(),
        total_ms=sp.sum(axis=1).mean(), params_M=sum(p.numel() for p in model.model.parameters()) / 1e6,
        ckpt_MB=Path(weights).stat().st_size / 1e6,
    )


def train_seconds(run_dir) -> float:
    df = pd.read_csv(Path(run_dir) / "results.csv")
    df.columns = [c.strip() for c in df.columns]
    return float(df["time"].iloc[-1])
