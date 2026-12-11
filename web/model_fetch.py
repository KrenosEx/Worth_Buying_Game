"""Unduh model SteamJudge (zip) kalau belum ada di folder lokal.

Dipakai saat build di Vercel (fetch_model.py) dan sebagai cadangan saat runtime.
"""
from __future__ import annotations

import os
import shutil
import tempfile
import urllib.request
import zipfile
from pathlib import Path

DEFAULT_MODEL_URL = "https://github.com/KrenosEx/Worth_Buying_Game/releases/download/model-v1/steamjudge-model.zip"
MODEL_URL = os.environ.get("MODEL_URL", DEFAULT_MODEL_URL)


def has_model(d: Path) -> bool:
    return (d / "model_config.json").exists() and (d / "head.pt").exists() and (d / "encoder" / "model.safetensors").exists()


def download_model(dest: Path, url: str = MODEL_URL) -> Path:
    if has_model(dest):
        return dest
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(suffix=".zip", delete=False, dir=dest.parent) as tmp:
        print(f"[model] mengunduh {url}", flush=True)
        with urllib.request.urlopen(url, timeout=120) as r:
            shutil.copyfileobj(r, tmp, length=4 << 20)
        tmp_path = Path(tmp.name)
    try:
        with zipfile.ZipFile(tmp_path) as z:
            z.extractall(dest)
    finally:
        tmp_path.unlink(missing_ok=True)
    if not has_model(dest):
        raise RuntimeError(f"Isi zip model tidak lengkap di {dest}")
    print(f"[model] siap di {dest}", flush=True)
    return dest
