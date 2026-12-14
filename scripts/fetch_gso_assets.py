#!/usr/bin/env python3
"""Fetch a small, curated slice of the Google Scanned Objects (GSO) MuJoCo asset pack.

Source repo: https://github.com/kevinzakka/mujoco_scanned_objects
  - MIT wrapper code, Google Scanned Objects themselves are CC-BY-4.0.
  - Every model folder contains ``model.xml``, ``model.obj``, ``texture.png`` and a
    V-HACD convex decomposition ``model_collision_<i>.obj`` (up to 32 parts).

This script ONLY downloads the 7 everyday objects used by
``scripts/eval_realistic_scenarios.py`` into the git-ignored directory
``third_party/mujoco_scanned_objects/models/<model_name>/``.

Design constraints
------------------
* Idempotent: a model whose ``manifest.json`` exists and whose files still match the
  recorded sizes/sha256 is skipped (``--force`` re-downloads).
* No git pollution: destination lives under ``third_party/`` which is in ``.gitignore``.
* Reproducible: pinned ``main`` commit resolved at first fetch and stored in
  ``third_party/mujoco_scanned_objects/REVISION.txt`` (override with ``--revision``).
* Offline-friendly: ``--offline`` only validates the local cache and exits non-zero
  when a required model is missing.

Usage
-----
    .venv/bin/python scripts/fetch_gso_assets.py            # download / verify
    .venv/bin/python scripts/fetch_gso_assets.py --list     # show catalog
    .venv/bin/python scripts/fetch_gso_assets.py --offline  # validate cache only
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEPLOY_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DEST = DEPLOY_ROOT / "third_party/mujoco_scanned_objects"
RAW_BASE = "https://raw.githubusercontent.com/kevinzakka/mujoco_scanned_objects/{rev}/models/{model}/{file}"
API_TREE = "https://api.github.com/repos/kevinzakka/mujoco_scanned_objects/git/trees/{rev}?recursive=1"

# Curated everyday objects: real texture, non-box geometry, V-HACD collision.
# ``role`` is documentation only; the evaluator decides how to use each model.
GSO_CATALOG: Dict[str, Dict[str, object]] = {
    "Cole_Hardware_Mug_Classic_Blue": {
        "role": "primary target: ceramic mug with handle and hollow interior",
        "max_width_m": 0.105,
        "mass_kg": 0.34,
    },
    "Room_Essentials_Mug_White_Yellow": {
        "role": "distractor mug (white/yellow ceramic)",
        "max_width_m": None,
        "mass_kg": 0.38,
    },
    "3M_Vinyl_Tape_Green_1_x_36_yd": {
        "role": "ring-shaped electrical tape roll, non-box",
        "max_width_m": None,
        "mass_kg": 0.25,
    },
    "Nestle_Nesquik_Chocolate_Powder_Flavored_Milk_Additive_109_Oz_Canister": {
        "role": "tall cylindrical canister",
        "max_width_m": 0.105,
        "mass_kg": 0.52,
    },
    "Great_Dinos_Triceratops_Toy": {
        "role": "irregular dinosaur toy",
        "max_width_m": None,
        "mass_kg": 0.30,
    },
    "Threshold_Bead_Cereal_Bowl_White": {
        "role": "ceramic bowl, cluttered-counter distractor",
        "max_width_m": None,
        "mass_kg": 0.42,
    },
    "Vans_Cereal_Honey_Nut_Crunch_11_oz_box": {
        "role": "real textured retail carton",
        "max_width_m": None,
        "mass_kg": 0.30,
    },
}

REQUIRED_FILES = ("model.xml", "model.obj", "texture.png")
USER_AGENT = "go2-mix-deploy-gso-fetcher/1.0 (+local evaluation fixture)"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get(url: str, timeout_s: float = 60.0, retries: int = 3) -> bytes:
    last: Optional[BaseException] = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return resp.read()
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as exc:
            last = exc
            if attempt == retries:
                break
            time.sleep(0.6 * attempt)
    raise RuntimeError(f"download failed after {retries} attempts: {url} ({last})")


def _asset_files_from_xml(xml_text: str) -> List[str]:
    """Extract every referenced asset file from a GSO model.xml."""
    files = re.findall(r'file="([^"]+)"', xml_text)
    return sorted({f for f in files if f and not f.startswith(("http://", "https://"))})


def _resolve_revision(explicit: Optional[str]) -> str:
    if explicit:
        return explicit.strip()
    try:
        data = json.loads(_http_get("https://api.github.com/repos/kevinzakka/mujoco_scanned_objects/commits/main", timeout_s=30.0))
        return str(data["sha"])
    except Exception:
        # raw.githubusercontent accepts the branch name; pinning is best-effort offline
        return "main"


def _model_dir(dest: Path, model_name: str) -> Path:
    return dest / "models" / model_name


def _manifest_path(dest: Path, model_name: str) -> Path:
    return _model_dir(dest, model_name) / "manifest.json"


def load_manifest(dest: Path, model_name: str) -> Optional[Dict[str, object]]:
    mp = _manifest_path(dest, model_name)
    if not mp.is_file():
        return None
    try:
        return json.loads(mp.read_text(encoding="utf-8"))
    except Exception:
        return None


def cache_is_complete(dest: Path, model_name: str) -> Tuple[bool, str]:
    """Check manifest + every recorded file exists with the recorded size/sha256."""
    man = load_manifest(dest, model_name)
    if man is None:
        return False, "no manifest"
    files = man.get("files") or {}
    mdir = _model_dir(dest, model_name)
    for name, meta in files.items():
        p = mdir / name
        if not p.is_file():
            return False, f"missing {name}"
        size = int(meta.get("size", -1))
        if p.stat().st_size != size:
            return False, f"size mismatch {name}"
        if meta.get("sha256") and _sha256(p) != meta["sha256"]:
            return False, f"sha mismatch {name}"
    for req in REQUIRED_FILES:
        if req not in files:
            return False, f"manifest lacks {req}"
    return True, "cached"


def fetch_model(
    model_name: str,
    dest: Path = DEFAULT_DEST,
    revision: str = "main",
    force: bool = False,
    timeout_s: float = 60.0,
) -> Dict[str, object]:
    """Download one model folder (idempotent) and return its parsed manifest."""
    if model_name not in GSO_CATALOG:
        raise KeyError(f"unknown GSO model {model_name!r}; see GSO_CATALOG")
    mdir = _model_dir(dest, model_name)
    mdir.mkdir(parents=True, exist_ok=True)

    ok, why = cache_is_complete(dest, model_name)
    if ok and not force:
        man = load_manifest(dest, model_name) or {}
        print(f"[skip] {model_name}: cached ({len(man.get('files', {}))} files)")
        return man

    print(f"[fetch] {model_name}: {why} -> downloading from revision {revision[:12]}")
    xml_bytes = _http_get(RAW_BASE.format(rev=revision, model=model_name, file="model.xml"), timeout_s)
    xml_text = xml_bytes.decode("utf-8", errors="replace")
    asset_files = _asset_files_from_xml(xml_text)
    if "model.obj" not in asset_files:
        asset_files.append("model.obj")
    if "texture.png" not in asset_files:
        asset_files.append("texture.png")
    # model.xml is written locally after the referenced assets
    files_meta: Dict[str, Dict[str, object]] = {}
    for fname in asset_files:
        if "/" in fname or fname.startswith("."):
            raise RuntimeError(f"unexpected nested asset path {fname!r} in {model_name}")
        target = mdir / fname
        if target.is_file() and not force:
            data = target.read_bytes()
        else:
            data = _http_get(RAW_BASE.format(rev=revision, model=model_name, file=fname), timeout_s)
            target.write_bytes(data)
        files_meta[fname] = {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    (mdir / "model.xml").write_bytes(xml_bytes)
    files_meta["model.xml"] = {"size": len(xml_bytes), "sha256": hashlib.sha256(xml_bytes).hexdigest()}

    manifest = {
        "model_name": model_name,
        "source_repo": "https://github.com/kevinzakka/mujoco_scanned_objects",
        "source_revision": revision,
        "license": "Google Scanned Objects: CC-BY-4.0; MuJoCo wrapper: MIT",
        "files": files_meta,
        "collision_mesh_count": len([f for f in asset_files if f.startswith("model_collision_")]),
        "catalog": GSO_CATALOG[model_name],
    }
    _manifest_path(dest, model_name).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(
        f"[ok]    {model_name}: {len(files_meta)} files, "
        f"{manifest['collision_mesh_count']} V-HACD collision meshes"
    )
    return manifest


def fetch_all(
    dest: Path = DEFAULT_DEST,
    revision: Optional[str] = None,
    force: bool = False,
    models: Optional[Iterable[str]] = None,
) -> int:
    rev = _resolve_revision(revision)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "REVISION.txt").write_text(rev + "\n", encoding="utf-8")
    # attribution kept next to the assets (also git-ignored, not a repo file)
    (dest / "ATTRIBUTION.md").write_text(
        "# Google Scanned Objects (MuJoCo port)\n\n"
        f"- Source: https://github.com/kevinzakka/mujoco_scanned_objects (pinned `{rev}`)\n"
        "- Objects: Google Scanned Objects, CC-BY-4.0 (https://registry.opendata.aws/google-scanned-objects/)\n"
        "- MuJoCo wrapper code: MIT\n\n"
        "Used only as local evaluation fixtures; downloaded by `scripts/fetch_gso_assets.py`.\n",
        encoding="utf-8",
    )
    names = list(models) if models else list(GSO_CATALOG)
    failures: List[str] = []
    for name in names:
        try:
            fetch_model(name, dest=dest, revision=rev, force=force)
        except Exception as exc:  # keep going so one bad model does not abort the batch
            failures.append(f"{name}: {exc}")
            print(f"[fail]  {name}: {exc}", file=sys.stderr)
    if failures:
        print(f"\n{len(failures)}/{len(names)} models failed:", file=sys.stderr)
        for f in failures:
            print("  -", f, file=sys.stderr)
        return 1
    print(f"\nAll {len(names)} models ready under {dest}")
    return 0


def validate_cache(dest: Path = DEFAULT_DEST) -> int:
    bad = 0
    for name in GSO_CATALOG:
        ok, why = cache_is_complete(dest, name)
        print(f"[{'ok' if ok else 'MISS'}] {name}: {why}")
        bad += 0 if ok else 1
    return 0 if bad == 0 else 1


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Fetch curated Google Scanned Objects for MuJoCo evaluation")
    ap.add_argument("--dest", type=str, default=str(DEFAULT_DEST))
    ap.add_argument("--revision", type=str, default=None, help="git revision/branch (default: pin current main SHA)")
    ap.add_argument("--force", action="store_true", help="re-download even when cache is valid")
    ap.add_argument("--models", nargs="+", default=None, help="subset of GSO_CATALOG model names")
    ap.add_argument("--list", action="store_true", help="print the curated catalog and exit")
    ap.add_argument("--offline", action="store_true", help="only validate the local cache")
    args = ap.parse_args(argv)

    if args.list:
        for name, meta in GSO_CATALOG.items():
            print(f"{name}\n    role={meta['role']} mass={meta['mass_kg']}kg max_width={meta['max_width_m']}")
        return 0
    dest = Path(args.dest).expanduser().resolve()
    if args.offline:
        return validate_cache(dest)
    return fetch_all(dest=dest, revision=args.revision, force=args.force, models=args.models)


if __name__ == "__main__":
    raise SystemExit(main())
