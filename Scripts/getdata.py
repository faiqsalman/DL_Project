"""Download helpers for Colab: fetch a zip from a link you copied from the BDD100K site, and refuse
to continue if what arrived is not really a zip (e.g. a login page saved under a .zip name)."""
from __future__ import annotations

import urllib.error
import urllib.request
import zipfile
from pathlib import Path


def check_zip(path, min_mb=1.0):
    """Raise a readable error unless `path` is a real zip of at least `min_mb` megabytes."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    size_mb = p.stat().st_size / 1e6
    if not zipfile.is_zipfile(p):
        head = p.read_bytes()[:100]
        raise RuntimeError(
            f"{p.name} is not a zip file (it starts with {head!r}). The link most likely needs your browser login. "
            "Download the file in your browser instead and put it in MyDrive/weather_det/raw/ (Option B).")
    if size_mb < min_mb:
        raise RuntimeError(f"{p.name} is only {size_mb:.1f} MB (expected at least {min_mb} MB) - incomplete download?")
    return size_mb


def fetch(url, dest, chunk=1 << 20, log_every_mb=500):
    """Stream `url` to `dest` (via dest + '.part', so a broken download is never mistaken for a finished one)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    done_mb, next_log = 0.0, log_every_mb
    try:
        r = urllib.request.urlopen(req)
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise RuntimeError(
                f"The server answered HTTP {e.code} ({e.reason}): this link only works inside your logged-in browser "
                "(or it has expired). Colab cannot use it.\n"
                "-> Download the file in your browser instead and put it in MyDrive/weather_det/raw/ (Option B), "
                "or see the 'images without login' option in this notebook.") from None
        raise RuntimeError(f"Download failed: HTTP {e.code} ({e.reason}) for {url[:80]}...") from None
    with r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        while True:
            buf = r.read(chunk)
            if not buf:
                break
            f.write(buf)
            done_mb += len(buf) / 1e6
            if done_mb >= next_log:
                print(f"  {dest.name}: {done_mb:,.0f} MB" + (f" of {total / 1e6:,.0f} MB" if total else ""), flush=True)
                next_log += log_every_mb
    part.replace(dest)
    print(f"  {dest.name}: finished, {done_mb:,.0f} MB")
    return dest
