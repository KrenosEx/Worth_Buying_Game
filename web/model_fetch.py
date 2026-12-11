"""Unduh model SteamJudge kalau belum ada di folder lokal.

Model (zip ~245 MB) disimpan di branch `model-files` repo ini, dipecah per 49 MB
supaya muat di GitHub tanpa Git LFS. File manifest.json berisi daftar potongan + sha256.
Dipakai saat build di Vercel (fetch_model.py) dan sebagai cadangan saat runtime.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_MODEL_BASE = "https://raw.githubusercontent.com/KrenosEx/Worth_Buying_Game/model-files"
MODEL_BASE = os.environ.get("MODEL_BASE_URL", DEFAULT_MODEL_BASE).rstrip("/")


def has_model(d: Path) -> bool:
    return (d / "model_config.json").exists() and (d / "head.pt").exists() and (d / "encoder" / "model.safetensors").exists()


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=180) as r:
        return r.read()


def download_model(dest: Path, base: str = MODEL_BASE) -> Path:
    if has_model(dest):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(_get(f"{base}/manifest.json"))
    whole = hashlib.sha256()
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False, dir=dest.parent) as tmp:
        for part in manifest["parts"]:
            print(f"[model] mengunduh {part['name']}", flush=True)
            data = _get(f"{base}/{part['name']}")
            if hashlib.sha256(data).hexdigest() != part["sha256"]:
                raise RuntimeError(f"Checksum {part['name']} tidak cocok")
            whole.update(data)
            tmp.write(data)
        tmp_path = Path(tmp.name)
    try:
        if whole.hexdigest() != manifest["sha256"]:
            raise RuntimeError("Checksum zip model tidak cocok")
        with zipfile.ZipFile(tmp_path) as z:
            z.extractall(dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    if not has_model(dest):
        raise RuntimeError(f"Isi zip model tidak lengkap di {dest}")
    print(f"[model] siap di {dest}", flush=True)
    return dest
