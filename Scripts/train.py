"""Run one training configuration on Colab (resumable, idempotent).

    cfg = RunConfig(name="R2_s_natural", mode="natural", seed=0)
    run(cfg, data_root="/content/data", runs_dir="/content/drive/MyDrive/weather_det/runs")

* If runs_dir/<name>/DONE.json exists the run is skipped.
* If runs_dir/<name>/weights/last.pt exists (session died) training resumes from it.
* Lists are rebuilt deterministically from (mode, seed), so a resumed session sees
  exactly the same training distribution.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

from .config import CLASSES
from .sampling import make_train_list
from .weather_aug import augment_entries


@dataclass
class RunConfig:
    name: str
    model: str = "yolo11s.pt"
    mode: str = "natural"          # natural | over | under
    aug_prob: float = 0.0          # >0: synthetic rain/fog on that fraction of non-adverse entries
    seed: int = 0
    epochs: int = 12
    imgsz: int = 640
    batch: int = 16
    n_total: int | None = None     # list entries per epoch (default: size of natural train split)
    max_repeat: float = 10.0       # cap on how many times one image may repeat (balanced modes)
    under_ref: str = "rainy"       # undersampling target: group name or integer
    weights: dict | None = None    # group weights for 'over' (default: equal)
    cache: str = "ram"             # 'ram' (~5 GB for 7k imgs at 640x360), 'disk' or ''
    workers: int = 2
    optimizer: str = "AdamW"       # fixed explicitly so every run uses the same optimizer
    lr0: float = 0.0007
    close_mosaic: int = 2          # default (10) would switch mosaic off for most of a short run
    warmup_epochs: int = 1
    deterministic: bool = True


def prepare(cfg: RunConfig, data_root, run_dir):
    """Write train.txt / val.txt / data.yaml for this run; return the yaml path."""
    data_root, run_dir = Path(data_root), Path(run_dir)
    meta = pd.read_csv(data_root / "meta" / "metadata.csv")
    names, summary = make_train_list(meta, cfg.mode, cfg.seed, cfg.n_total, cfg.weights, cfg.max_repeat, cfg.under_ref)
    if cfg.aug_prob > 0:
        paths, kinds = augment_entries(names, dict(zip(meta["name"], meta["group"])), data_root, cfg.aug_prob, cfg.seed)
        summary["aug_entries"] = kinds
    else:
        paths = [(data_root / "images" / "pool" / n).as_posix() for n in names]
    val = [(data_root / "images" / "pool" / n).as_posix() for n in sorted(meta.loc[meta["split"] == "val", "name"])]
    (run_dir / "train.txt").write_text("\n".join(paths) + "\n")
    (run_dir / "val.txt").write_text("\n".join(val) + "\n")
    (run_dir / "list_summary.json").write_text(json.dumps(summary, indent=2))
    yaml = [f"path: {data_root.as_posix()}", f"train: {(run_dir / 'train.txt').as_posix()}",
            f"val: {(run_dir / 'val.txt').as_posix()}", "names:"]
    yaml += [f"  {i}: {c}" for i, c in enumerate(CLASSES)]
    (run_dir / "data.yaml").write_text("\n".join(yaml) + "\n")
    print(f"[{cfg.name}] list summary: {summary}")
    return run_dir / "data.yaml"


def _epochs_logged(run_dir) -> int:
    res = Path(run_dir) / "results.csv"
    if not res.exists():
        return 0
    try:
        return len(pd.read_csv(res))
    except Exception:  # noqa: BLE001  empty / half-written file
        return 0


def _env_info():
    import torch
    import ultralytics
    return dict(
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        torch=torch.__version__, ultralytics=ultralytics.__version__,
    )


def run(cfg: RunConfig, data_root="/content/data", runs_dir="/content/drive/MyDrive/weather_det/runs"):
    run_dir = Path(runs_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "DONE.json").exists():
        print(f"[{cfg.name}] already done - skipping")
        return run_dir
    data_yaml = prepare(cfg, data_root, run_dir)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))

    from ultralytics import YOLO
    t0 = time.time()
    last = run_dir / "weights" / "last.pt"
    if last.exists() and _epochs_logged(run_dir) >= cfg.epochs:
        # Session died after the final epoch but before DONE.json was written.  Do NOT call resume=True here:
        # on a finished checkpoint Ultralytics silently starts a brand-new default training instead.
        print(f"[{cfg.name}] all {cfg.epochs} epochs already trained - only writing DONE.json")
    elif last.exists():
        print(f"[{cfg.name}] resuming from {last} ({_epochs_logged(run_dir)}/{cfg.epochs} epochs done)")
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(cfg.model).train(
            data=str(data_yaml), epochs=cfg.epochs, imgsz=cfg.imgsz, batch=cfg.batch, seed=cfg.seed,
            deterministic=cfg.deterministic, project=str(Path(runs_dir)), name=cfg.name, exist_ok=True,
            patience=cfg.epochs,  # no early stopping: identical stopping rule for every method
            optimizer=cfg.optimizer, lr0=cfg.lr0, close_mosaic=cfg.close_mosaic, warmup_epochs=cfg.warmup_epochs,
            cache=cfg.cache or False, workers=cfg.workers, amp=True, plots=True,
        )
    done = dict(finished=time.strftime("%Y-%m-%d %H:%M:%S"), session_seconds=round(time.time() - t0), **_env_info())
    res = run_dir / "results.csv"
    if res.exists():
        df = pd.read_csv(res)
        df.columns = [c.strip() for c in df.columns]
        if "time" in df.columns:
            done["train_seconds_total"] = float(df["time"].iloc[-1])
            done["seconds_per_epoch"] = float(df["time"].iloc[-1]) / len(df)
    (run_dir / "DONE.json").write_text(json.dumps(done, indent=2))
    print(f"[{cfg.name}] done: {done}")
    return run_dir
