#!/usr/bin/env python3
"""Download the third-party inputs listed in workflows/<family>/assets/fetch.txt.

    python3 workflows/lib/fetch_assets.py              # every family
    python3 workflows/lib/fetch_assets.py 3d pan2      # some

Each line is `sha256  url  [name]`; files land in <family>/assets/fetched/ (git-
ignored) and are verified against the hash, so a moved or changed upstream file is
an error rather than a silently different input. URLs are pinned to commits.
Inputs we made ourselves, or that are not published as files, are checked in
under <family>/assets/ instead.
"""
import glob
import hashlib
import os
import sys
import urllib.request

from lanes import WORKFLOWS

UA = os.environ.get("ASSET_FETCH_UA",
                    "comfyui-nvidia-image asset fetch/1.0 (+https://github.com/idoru/comfyui-nvidia-image)")


def entries(family):
    path = os.path.join(WORKFLOWS, family, "assets", "fetch.txt")
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        line = line.split("#", 1)[0].strip() if line.lstrip().startswith("#") else line.strip()
        if not line:
            continue
        parts = line.split()
        sha, url = parts[0], parts[1]
        name = parts[2] if len(parts) > 2 else url.rsplit("/", 1)[-1]
        out.append((sha, url, os.path.join(WORKFLOWS, family, "assets", "fetched", name)))
    return out


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch(families=None, quiet=False):
    """Fetch what is missing; returns the number of files downloaded."""
    if not families:
        families = sorted(os.path.basename(os.path.dirname(os.path.dirname(p)))
                          for p in glob.glob(os.path.join(WORKFLOWS, "*", "assets", "fetch.txt")))
    n = 0
    for fam in families:
        for sha, url, dest in entries(fam):
            if os.path.exists(dest) and sha256(dest) == sha:
                continue
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            if not quiet:
                print("  fetch %s/%s" % (fam, os.path.relpath(dest, os.path.join(WORKFLOWS, fam))), flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            tmp = dest + ".part"
            with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
                while True:
                    block = r.read(1 << 20)
                    if not block:
                        break
                    f.write(block)
            got = sha256(tmp)
            if got != sha:
                os.remove(tmp)
                raise RuntimeError("%s: sha256 %s, expected %s" % (url, got, sha))
            os.replace(tmp, dest)
            n += 1
    return n


if __name__ == "__main__":
    n = fetch(sys.argv[1:])
    print("%d file(s) downloaded" % n)
