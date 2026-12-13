"""Synthetic fog / rain used by Ablation 2 (offline, so it works with any Ultralytics version).

Augmented copies REPLACE (not add to) entries of the balanced training list, so total
training exposure stays identical to the plain balanced run.  Labels are unchanged
because only pixel values change.  Only entries from non-adverse groups
(clear / night / other) are touched, with probability `p`.
"""
from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def add_fog(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Atmospheric-scattering style haze: out = I*t + A*(1-t), denser towards the horizon."""
    a = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    H, W = a.shape[:2]
    horizon = rng.uniform(0.35, 0.50) * H
    y = np.arange(H, dtype=np.float32)[:, None]
    rel = np.clip((y - horizon) / (H - horizon), 0.05, 1.0)  # ~0 far (horizon), 1 near (bottom)
    t = np.exp(-rng.uniform(0.06, 0.20) / rel)  # (H,1) transmission
    noise = (rng.random((6, 10)) * 255).astype(np.uint8)
    noise = np.asarray(Image.fromarray(noise).resize((W, H), Image.BICUBIC), dtype=np.float32) / 255.0
    t = np.clip(t * (0.85 + 0.30 * noise), 0.0, 1.0)[..., None]  # (H,W,1)
    airlight = rng.uniform(0.75, 0.95)
    out = a * t + airlight * (1.0 - t)
    res = Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))
    return res.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))


def add_rain(img: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Bright slanted streaks + slight darkening and contrast loss."""
    img = img.convert("RGB")
    W, H = img.size
    streak = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(streak)
    angle = math.radians(rng.uniform(-15, 15))
    scale = H / 360.0
    for _ in range(int(rng.uniform(0.0003, 0.0010) * W * H)):
        x, y = rng.uniform(0, W), rng.uniform(0, H)
        L = rng.uniform(8, 22) * scale
        d.line([(x, y), (x + L * math.sin(angle), y + L * math.cos(angle))], fill=int(rng.uniform(120, 230)), width=1)
    streak = streak.filter(ImageFilter.GaussianBlur(0.6))
    a = np.asarray(img, dtype=np.float32) / 255.0
    m = np.asarray(streak, dtype=np.float32)[..., None] / 255.0
    mix = rng.uniform(0.10, 0.25)
    a = (a * (1 - mix) + 0.55 * mix) * rng.uniform(0.82, 0.95)  # wash out + darken
    a = np.clip(a + 0.6 * m, 0.0, 1.0)
    return Image.fromarray((a * 255).astype(np.uint8))


def augment_entries(names, group_of, data_root, p, seed):
    """Return one image path per list entry; a random subset of non-adverse entries
    point to freshly written fog/rain copies (labels copied alongside)."""
    root = Path(data_root)
    img_dir, lbl_dir = root / "images" / "aug", root / "labels" / "aug"
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    paths, kinds = [], {"fog": 0, "rain": 0}
    for k, name in enumerate(names):
        src = root / "images" / "pool" / name
        rng = np.random.default_rng([seed, k])  # deterministic per entry -> identical after a Colab restart
        if group_of[name] in ("rainy", "foggy") or rng.random() >= p:
            paths.append(src.as_posix())
            continue
        kind = "fog" if rng.random() < 0.5 else "rain"
        stem = Path(name).stem
        dst = img_dir / f"{k:05d}_{kind}_{name}"
        if not dst.exists():
            with Image.open(src) as im:
                (add_fog if kind == "fog" else add_rain)(im, rng).save(dst, quality=90)
            shutil.copyfile(root / "labels" / "pool" / f"{stem}.txt", lbl_dir / f"{k:05d}_{kind}_{stem}.txt")
        kinds[kind] += 1
        paths.append(dst.as_posix())
    return paths, kinds
