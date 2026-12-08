"""Pinned MuJoCo Menagerie Franka Panda: one-time fetch (stdlib only, works on Windows) and offline verification.

Adapted from track4-sim-resources ``physics_replay/models.py``: Panda folder only, ``urllib`` instead of ``curl``.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

COMMIT = "f054586a8e90465d49ee5be15335c4a0c7f57caf"
REPOSITORY = "https://github.com/google-deepmind/mujoco_menagerie"
DIRECTORY = "franka_emika_panda"
PANDA_XML = "franka_emika_panda/panda.xml"
RECEIPT = "receipt.json"
DEFAULT_CACHE = Path(__file__).resolve().parents[2] / ".cache" / "menagerie"


def cache_dir() -> Path:
    """``$ROBOT_LAB_MODELS`` if set, else ``.cache/menagerie`` next to ``robot_lab`` (gitignored)."""
    return Path(os.environ.get("ROBOT_LAB_MODELS", DEFAULT_CACHE))


def _git_blob_sha(content: bytes) -> str:
    return hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()


def _get(url: str, tries: int = 4) -> bytes:
    for attempt in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "robot-lab-model-fetch"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.read()
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


def fetch_models(cache: Path | None = None) -> dict:
    """Download ``franka_emika_panda/`` at COMMIT (about 33 MB) and write a SHA-256 receipt.

    Files already present are kept only if their git blob SHA matches upstream.
    """
    cache = Path(cache or cache_dir())
    tree = json.loads(_get(f"https://api.github.com/repos/google-deepmind/mujoco_menagerie/git/trees/{COMMIT}?recursive=1"))
    if tree.get("truncated") or "tree" not in tree:
        raise RuntimeError("upstream Menagerie tree listing is incomplete")
    blobs = {i["path"]: i["sha"] for i in tree["tree"] if i["type"] == "blob"
             and i["path"].split("/")[0] == DIRECTORY and not i["path"].endswith((".png", ".gif", ".jpg"))}
    if PANDA_XML not in blobs:
        raise RuntimeError(f"upstream is missing {PANDA_XML}")

    def fetch_one(rel: str) -> tuple[str, str]:
        dst = cache / rel
        if dst.exists() and _git_blob_sha(dst.read_bytes()) == blobs[rel]:
            content = dst.read_bytes()
        else:
            content = _get(f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{COMMIT}/{rel}")
            if _git_blob_sha(content) != blobs[rel]:
                raise ValueError(f"downloaded file differs from upstream blob: {rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
        return rel, hashlib.sha256(content).hexdigest()

    with ThreadPoolExecutor(8) as pool:
        hashes = dict(pool.map(fetch_one, sorted(blobs)))
    receipt = {"repository": REPOSITORY, "commit": COMMIT, "files": hashes}
    (cache / RECEIPT).write_text(json.dumps(receipt, indent=1, sort_keys=True))
    return receipt


def verify_models(cache: Path | None = None) -> str:
    """Check every Panda file listed in the receipt offline; return the receipt's own SHA-256."""
    cache = Path(cache or cache_dir())
    path = cache / RECEIPT
    if not path.exists():
        raise FileNotFoundError(f"no model receipt in {cache}; run `python run_all.py fetch-models` once (needs internet)")
    receipt = json.loads(path.read_text())
    if receipt.get("commit") != COMMIT:
        raise ValueError(f"model cache commit {receipt.get('commit')} != pinned {COMMIT}")
    panda = {k: v for k, v in receipt["files"].items() if k.startswith(DIRECTORY + "/")}
    if PANDA_XML not in panda:
        raise ValueError("receipt has no Panda model")
    for rel, digest in panda.items():
        p = cache / rel
        if not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest() != digest:
            raise ValueError(f"model file missing or modified: {rel}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ensure_models(cache: Path | None = None) -> Path:
    """Verify the cache, fetching once if there is no receipt yet. Returns the cache directory."""
    cache = Path(cache or cache_dir())
    try:
        verify_models(cache)
    except FileNotFoundError:
        print(f"[robot_lab] downloading the Franka Panda model (MuJoCo Menagerie @ {COMMIT[:8]}) into {cache} ...")
        fetch_models(cache)
        verify_models(cache)
    return cache
