"""BDD100K -> study dataset.

Run this on the machine that holds the raw BDD100K files (your PC is fine), then
upload the single output zip to Google Drive.  It

  1. reads the official train/val detection label JSONs,
  2. assigns every image to one condition group (clear/rainy/foggy/night/other),
  3. draws the training pool (uniform sample of the official train set, plus ALL
     foggy train images because Foggy is extremely rare) and splits it into
     train / held-out val (stratified by group),
  4. takes the official 10k val images as the test set,
  5. writes resized images + YOLO labels + metadata.csv + gt.json + counts.txt,
  6. zips everything into <out>/weather_det_data.zip.

Examples (PowerShell, from the weather_det folder):
  # straight from the downloaded zips - nothing to unzip (needs only ~1-2 GB of free space for the output)
  python -m wd.prep --images_zip E:\\bdd100k_images_100k.zip --labels_zip E:\\det_20_labels.zip --out E:\\bdd_prepared
  # or from an unzipped folder
  python -m wd.prep --bdd_root D:\\bdd --out D:\\bdd_prepared
"""
from __future__ import annotations

import argparse
import io
import json
import os
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image

from .config import CAT_ALIAS, CLASS_ID, CLASSES, GROUPS, assign_group


# ----------------------------------------------------------------------------- locating raw files
def locate_bdd(root):
    """Find the label JSONs and image folders inside an unzipped BDD100K tree.

    Understands  <root>[/bdd100k]/labels/det_20/det_{train,val}.json  (Detection 2020 labels) and the older
    labels/bdd100k_labels_images_{train,val}.json, plus  <root>[/bdd100k]/images/100k/{train,val}.
    """
    root = Path(root)
    bases = [root, root / "bdd100k"]

    def first(paths):
        return next((p for p in paths if p.exists()), None)

    out = {}
    for split in ("train", "val"):
        j = first([b / "labels" / "det_20" / f"det_{split}.json" for b in bases]
                  + [b / "labels" / f"det_{split}.json" for b in bases]
                  + [b / "labels" / f"bdd100k_labels_images_{split}.json" for b in bases])
        if j is None:
            hits = sorted(root.rglob(f"det_{split}.json")) or sorted(root.rglob(f"bdd100k_labels_images_{split}.json"))
            j = hits[0] if hits else None
        d = first([b / "images" / "100k" / split for b in bases])
        if d is None:
            hits = [p for p in root.rglob(split) if p.is_dir() and p.parent.name == "100k"]
            d = hits[0] if hits else None
        if j is None or d is None:
            raise FileNotFoundError(f"could not find the {split} label JSON and/or images/100k/{split} under {root}")
        out[f"{split}_json"], out[f"{split}_images"] = str(j), str(d)
    return out


# ----------------------------------------------------------------------------- image / label sources
class DirSource:
    """Images from an unzipped folder (…/images/100k/train)."""

    def __init__(self, folder):
        self.folder = Path(folder)

    def open(self, name):
        p = self.folder / name
        return Image.open(p) if p.exists() else None

    def __str__(self):
        return str(self.folder)


class ZipSource:
    """Images read straight out of the big BDD zip (…/100k/<split>/NAME.jpg) - no unzipping of 100k files."""

    def __init__(self, zf, split):
        self.zf, self.split, self.members = zf, split, {}
        for n in zf.namelist():
            if n.lower().endswith(".jpg") and f"/100k/{split}/" in "/" + n:
                self.members[n.rsplit("/", 1)[-1]] = n
        if not self.members:
            raise FileNotFoundError(f"no .../100k/{split}/*.jpg images inside {zf.filename}")

    def open(self, name):
        m = self.members.get(name)
        return Image.open(io.BytesIO(self.zf.read(m))) if m else None

    def __str__(self):
        return f"{self.zf.filename}::{self.split}"


def _frame_from_per_image(d, member):
    """2018 per-image label file {name, attributes, frames:[{objects:[...]}]} -> the frame format parse_items expects.
    Only the fields we use are kept, which keeps 70 000 of these small in memory."""
    labels = []
    for fr in d.get("frames") or []:
        for o in fr.get("objects") or []:
            a = o.get("attributes") or {}
            labels.append({"category": o.get("category"), "box2d": o.get("box2d"),
                           "attributes": {k: True for k in ("crowd", "ignore") if a.get(k)}})
    return {"name": member.rsplit("/", 1)[-1].rsplit(".", 1)[0] + ".jpg", "attributes": d.get("attributes") or {},
            "labels": labels}


def load_labels_from_zip(zip_path, split):
    """Labels straight out of a labels zip.  Understands three layouts:
       * det_<split>.json                         (Detection 2020 release, one file per split)
       * bdd100k_labels_images_<split>.json       (2018 release, one file per split)
       * 100k/<split>/<image>.json                (2018 'per-image' release, one small file per picture)"""
    with zipfile.ZipFile(zip_path) as z:
        names = z.namelist()
        cands = [n for n in names
                 if n.endswith(f"det_{split}.json") or n.endswith(f"bdd100k_labels_images_{split}.json")]
        if cands:
            cands.sort(key=lambda n: ("det_20" not in n, len(n)))  # prefer the 2020 labels
            return json.loads(z.read(cands[0]).decode("utf-8"))
        per_image = sorted(n for n in names if n.lower().endswith(".json") and f"/100k/{split}/" in "/" + n)
        if not per_image:
            raise FileNotFoundError(
                f"no label JSONs for '{split}' inside {zip_path} (looked for det_{split}.json, "
                f"bdd100k_labels_images_{split}.json and 100k/{split}/*.json)")
        print(f"  reading {len(per_image):,} per-image {split} label files ...", flush=True)
        return [_frame_from_per_image(json.loads(z.read(n).decode("utf-8")), n) for n in per_image]


# ----------------------------------------------------------------------------- parsing
def parse_items(raw, clear_daytime_only=False):
    """BDD/Scalabel detection JSON -> list of dicts with boxes (cls, x1, y1, x2, y2, crowd).

    `crowd` here means "ignore region": boxes flagged crowd OR ignore are skipped by the official evaluation."""
    items = []
    for it in raw:
        attrs = it.get("attributes") or {}
        name = it["name"]
        if not name.lower().endswith(".jpg"):
            name += ".jpg"
        boxes = []
        for lb in it.get("labels") or []:
            b = lb.get("box2d")
            cat = CAT_ALIAS.get(lb.get("category"), lb.get("category"))
            if b is None or cat not in CLASS_ID:
                continue  # drops lane / drivable-area polygons etc.
            lattr = lb.get("attributes") or {}
            crowd = bool(lattr.get("crowd", False) or lattr.get("ignore", False))
            boxes.append((CLASS_ID[cat], float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"]), crowd))
        weather = attrs.get("weather", "undefined")
        tod = attrs.get("timeofday", "undefined")
        items.append(dict(
            name=name, weather=weather, scene=attrs.get("scene", "undefined"), timeofday=tod,
            group=assign_group(weather, tod, clear_daytime_only), boxes=boxes,
        ))
    items.sort(key=lambda d: d["name"])  # deterministic regardless of JSON order
    return items


# ----------------------------------------------------------------------------- splitting
def build_pool(items, pool_size, seed, include_all=("foggy",)):
    """Uniform random sample of `pool_size` images, forcing in every image of the
    groups in `include_all` (Foggy would otherwise contribute only a handful)."""
    rng = random.Random(seed)
    forced = [it for it in items if it["group"] in include_all]
    rest = [it for it in items if it["group"] not in include_all]
    k = max(0, pool_size - len(forced))
    return forced + rng.sample(rest, min(k, len(rest)))


def split_holdout(pool, val_frac, seed):
    """Stratified (by group) split of the pool into train / held-out val."""
    rng = random.Random(seed + 1)
    train, val = [], []
    for g in GROUPS:
        members = sorted((it for it in pool if it["group"] == g), key=lambda d: d["name"])
        rng.shuffle(members)
        n_val = round(val_frac * len(members))
        if len(members) >= 2:
            n_val = max(1, n_val)
        else:
            n_val = 0
        val += members[:n_val]
        train += members[n_val:]
    return train, val


# ----------------------------------------------------------------------------- writing
def _norm_box(x1, y1, x2, y2, w, h):
    x1, x2 = sorted((min(max(x1, 0.0), w), min(max(x2, 0.0), w)))
    y1, y2 = sorted((min(max(y1, 0.0), h), min(max(y2, 0.0), h)))
    if x2 - x1 < 1.0 or y2 - y1 < 1.0:
        return None
    return x1 / w, y1 / h, x2 / w, y2 / h


def _process(args):
    it, source, img_out, lbl_out, width, crowd_mode = args
    img = source.open(it["name"])
    if img is None:
        return None
    with img as im:
        im = im.convert("RGB")
        w0, h0 = im.size
        h = round(width * h0 / w0)
        im.resize((width, h), Image.BILINEAR).save(Path(img_out) / it["name"], quality=90)
    lines, gt, n_crowd = [], [], 0
    for cls, x1, y1, x2, y2, crowd in it["boxes"]:
        nb = _norm_box(x1, y1, x2, y2, w0, h0)
        if nb is None:
            continue
        n_crowd += int(crowd)
        gt.append([cls, *[round(v, 6) for v in nb], int(crowd)])  # ground truth keeps crowd boxes (ignored in eval)
        if crowd and crowd_mode == "drop":
            continue
        x1n, y1n, x2n, y2n = nb
        lines.append(f"{cls} {(x1n + x2n) / 2:.6f} {(y1n + y2n) / 2:.6f} {x2n - x1n:.6f} {y2n - y1n:.6f}")
    (Path(lbl_out) / (Path(it["name"]).stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
    return dict(name=it["name"], width=w0, height=h0, n_boxes=len(gt), n_crowd=n_crowd, gt=gt)


def write_split(items, split_name, source, data_dir, sub, width, crowd_mode, workers):
    img_out = Path(data_dir) / "images" / sub
    lbl_out = Path(data_dir) / "labels" / sub
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)
    jobs = [(it, source, img_out, lbl_out, width, crowd_mode) for it in items]
    rows, gts, missing = [], {}, 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        try:
            from tqdm import tqdm
            results = list(tqdm(ex.map(_process, jobs), total=len(jobs), desc=f"{split_name}"))
        except ImportError:
            results = list(ex.map(_process, jobs))
    for it, res in zip(items, results):
        if res is None:
            missing += 1
            continue
        rows.append(dict(
            name=it["name"], split=split_name, group=it["group"], weather=it["weather"], scene=it["scene"],
            timeofday=it["timeofday"], n_boxes=res["n_boxes"], n_crowd=res["n_crowd"],
            width=res["width"], height=res["height"],
        ))
        if split_name != "train":  # GT json only needed for the evaluator (val + test)
            gts[it["name"]] = dict(w=res["width"], h=res["height"], boxes=res["gt"])
    if missing:
        print(f"WARNING: {missing} {split_name} images listed in the JSON were not found in {source} and were skipped")
    return rows, gts


def counts_report(meta, test_gts):
    out = []
    out.append("Images per group and split")
    out.append(pd.crosstab(meta["group"], meta["split"], margins=True).to_string())
    inst = {}
    for name, g in test_gts.items():
        for b in g["boxes"]:
            inst[(name, b[0])] = inst.get((name, b[0]), 0) + 1
    t = meta[meta.split == "test"].set_index("name")["group"]
    rows = [(t[n], CLASSES[c], k) for (n, c), k in inst.items() if n in t.index]
    if rows:
        df = pd.DataFrame(rows, columns=["group", "class", "n"])
        out.append("\nTest-set instances per group and class")
        out.append(df.pivot_table(index="group", columns="class", values="n", aggfunc="sum", fill_value=0).to_string())
    return "\n".join(out)


def zip_dir(root, zip_path):
    root = Path(root)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_STORED) as z:  # JPEGs do not compress
        for p in sorted((root / "data").rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(root).as_posix())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images_zip", help="the 100K-images zip as downloaded - read directly, no need to unzip")
    ap.add_argument("--labels_zip", help="the detection-labels zip as downloaded - read directly, no need to unzip")
    ap.add_argument("--bdd_root", help="unzipped BDD100K folder; the four paths below are then found automatically")
    ap.add_argument("--train_json")
    ap.add_argument("--val_json")
    ap.add_argument("--train_images")
    ap.add_argument("--val_images")
    ap.add_argument("--out", required=True)
    ap.add_argument("--pool_size", type=int, default=8000, help="images drawn from the official train set")
    ap.add_argument("--val_frac", type=float, default=0.125, help="held-out fraction of the pool")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--width", type=int, default=640, help="resized image width (height keeps 16:9)")
    ap.add_argument("--include_all", nargs="*", default=["foggy"], help="groups whose train images are all kept")
    ap.add_argument("--clear_daytime_only", action="store_true")
    ap.add_argument("--crowd", choices=["drop", "keep"], default="drop", help="crowd boxes in TRAINING labels")
    ap.add_argument("--test_limit", type=int, default=0, help="debug: only use the first N test images")
    ap.add_argument("--no_zip", action="store_true")
    a = ap.parse_args(argv)
    need_images, need_labels = not a.images_zip, not a.labels_zip
    if a.bdd_root and (need_images or need_labels):
        for k, v in locate_bdd(a.bdd_root).items():
            if getattr(a, k) is None:
                setattr(a, k, v)
    missing = ([f"--{k}" for k in ("train_images", "val_images") if need_images and getattr(a, k) is None]
               + [f"--{k}" for k in ("train_json", "val_json") if need_labels and getattr(a, k) is None])
    if missing:
        ap.error(f"give --images_zip/--labels_zip, or --bdd_root, or all of: {', '.join(missing)}")
    print("using:", {k: getattr(a, k) for k in ("images_zip", "labels_zip", "train_json", "val_json", "train_images", "val_images")
                     if getattr(a, k)})

    workers = min(32, (os.cpu_count() or 4) * 2)
    out = Path(a.out)
    data_dir = out / "data"
    (data_dir / "meta").mkdir(parents=True, exist_ok=True)

    print("reading label files ...")
    if a.labels_zip:
        raw_train, raw_val = load_labels_from_zip(a.labels_zip, "train"), load_labels_from_zip(a.labels_zip, "val")
    else:
        raw_train, raw_val = (json.load(open(p, encoding="utf-8")) for p in (a.train_json, a.val_json))
    if a.images_zip:
        print("indexing the images zip ...")
        zf = zipfile.ZipFile(a.images_zip)
        train_src, val_src = ZipSource(zf, "train"), ZipSource(zf, "val")
    else:
        train_src, val_src = DirSource(a.train_images), DirSource(a.val_images)
    train_items = parse_items(raw_train, a.clear_daytime_only)
    test_items = parse_items(raw_val, a.clear_daytime_only)
    del raw_train, raw_val
    if a.test_limit:
        test_items = test_items[: a.test_limit]

    pool = build_pool(train_items, a.pool_size, a.seed, tuple(a.include_all))
    tr, va = split_holdout(pool, a.val_frac, a.seed)
    print(f"pool={len(pool)} train={len(tr)} holdout-val={len(va)} test={len(test_items)}")

    rows, gts = [], {}
    for items, name, src, sub in [(tr, "train", train_src, "pool"), (va, "val", train_src, "pool"),
                                  (test_items, "test", val_src, "test")]:
        r, g = write_split(items, name, src, data_dir, sub, a.width, a.crowd, workers)
        rows += r
        gts.update(g)

    meta = pd.DataFrame(rows)
    meta.to_csv(data_dir / "meta" / "metadata.csv", index=False)
    (data_dir / "meta" / "gt.json").write_text(json.dumps(gts))
    report = counts_report(meta, {k: v for k, v in gts.items() if k in set(meta[meta.split == "test"].name)})
    (data_dir / "meta" / "counts.txt").write_text(report)
    (data_dir / "meta" / "prep_args.json").write_text(json.dumps(vars(a), indent=2))
    print("\n" + report)

    if not a.no_zip:
        zp = out / "weather_det_data.zip"
        print(f"\nzipping -> {zp}")
        zip_dir(out, zp)
        print(f"done: {zp.stat().st_size / 1e9:.2f} GB.  Upload it (and the weather_det folder) to Google Drive.")


if __name__ == "__main__":
    main()
