"""SteamJudge web: masukkan link Steam, dapatkan verdict + alasan + bukti dari model DistilBERT.

Jalankan lokal:  uvicorn app:app --port 7860
Deploy: Vercel (lihat README.md). Model diunduh dari MODEL_URL kalau folder model/ kosong.
"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import layakbeli_core as core
from model_fetch import download_model, has_model

ROOT = Path(__file__).resolve().parent
MODEL_DIR = Path(os.environ.get("LAYAKBELI_MODEL_DIR", ROOT / "model"))
TMP_MODEL_DIR = Path(tempfile.gettempdir()) / "steamjudge-model"
STATIC_DIR = ROOT / "static"
CACHE_TTL_S = 60 * 60
MAX_REVIEWS = 500

torch.set_num_threads(max(1, os.cpu_count() or 1))
app = FastAPI(title="SteamJudge", docs_url="/api/docs", redoc_url=None)

_predictor: core.LayakBeliPredictor | None = None
_predictor_lock = threading.Lock()
_analysis_lock = threading.Semaphore(1)   # satu analisis berat sekaligus (CPU server kecil)
_cache: dict[tuple, tuple[float, dict]] = {}


def get_predictor() -> core.LayakBeliPredictor:
    global _predictor
    with _predictor_lock:
        if _predictor is None:
            model_dir = MODEL_DIR
            if not has_model(model_dir):
                try:
                    model_dir = download_model(TMP_MODEL_DIR)
                except Exception as e:
                    raise HTTPException(503, f"Model belum tersedia: {e}")
            _predictor = core.LayakBeliPredictor(model_dir, device="cpu")
        return _predictor


def game_info(appid: int) -> dict:
    """Nama, gambar header, genre, harga, tanggal rilis dari Steam Store."""
    info = {"appid": appid, "name": str(appid), "header_image": None, "genres": [], "price": None,
            "release_date": None, "developers": [], "store_url": f"https://store.steampowered.com/app/{appid}/"}
    try:
        data = core._get(core.DETAILS_URL, {"appids": appid, "l": "english", "cc": "id"})
        entry = data.get(str(appid), {})
        if not entry.get("success"):
            return info
        d = entry["data"]
        info.update({
            "name": d.get("name") or info["name"],
            "header_image": d.get("header_image"),
            "genres": [g["description"] for g in d.get("genres", [])][:4],
            "price": "Gratis" if d.get("is_free") else (d.get("price_overview") or {}).get("final_formatted"),
            "release_date": (d.get("release_date") or {}).get("date"),
            "developers": d.get("developers", [])[:2],
            "type": d.get("type"),
        })
    except Exception:
        pass
    return info


def to_jsonable(obj):
    return json.loads(json.dumps(obj, default=lambda o: o.item() if hasattr(o, "item") else str(o)))


def build_report(appid: int, n: int, days: int) -> dict:
    t0 = time.perf_counter()
    info = game_info(appid)
    min_ts = int(time.time()) - days * 86400 if days else None
    try:
        raw, summary = core.fetch_reviews(appid, n, "all", "english", "recent", min_timestamp=min_ts, sleep=0.2)
    except Exception as e:
        raise HTTPException(502, f"Gagal mengambil review dari Steam: {e}")
    if not raw:
        raise HTTPException(404, "Game ini tidak punya review berbahasa Inggris pada periode tersebut.")
    df = core.reviews_to_df(raw, appid, info["name"])
    t_fetch = time.perf_counter() - t0

    predictor = get_predictor()
    with _analysis_lock:
        report, per_review = predictor.analyze(df, mc_samples=20, max_sentences=800)

    # contoh review paling yakin di tiap arah, dengan kata penentu
    def samples(mask, ascending):
        rows = per_review[mask].sort_values("prob_recommended", ascending=ascending).head(3)
        out = []
        for _, r in rows.iterrows():
            text = str(r["review"])[:420]
            out.append({
                "text": text, "prob": float(r["prob_recommended"]),
                "steam_label": int(r["label"]) if "label" in r else None,
                "playtime_h": round(float(r.get("playtime_at_review_h") or 0), 1),
            })
        return out

    pos_mask = per_review["pred_label"] == 1
    report["samples"] = {"positive": samples(pos_mask, False), "negative": samples(~pos_mask, True)}
    report["game"] = info
    report["steam_summary"] = {k: summary.get(k) for k in ["review_score_desc", "total_positive", "total_negative", "total_reviews"]}
    report["request"] = {"n_requested": n, "days": days, "n_fetched": len(raw)}
    report["timing"] = {"fetch_s": round(t_fetch, 1), "model_s": report.get("runtime_s"), "total_s": round(time.perf_counter() - t0, 1)}
    return to_jsonable(report)


@app.get("/api/health")
def health():
    return {"ok": True, "model_bundled": has_model(MODEL_DIR), "model_loaded": _predictor is not None}


@app.get("/api/analyze")
def analyze(game: str = Query(..., description="Link store Steam atau appid"),
            n: int = Query(200, ge=30, le=MAX_REVIEWS), days: int = Query(0, ge=0, le=365)):
    try:
        appid = core.parse_appid(game)
    except ValueError:
        raise HTTPException(400, "Link tidak dikenali. Contoh: https://store.steampowered.com/app/367520/Hollow_Knight/")
    key = (appid, n, days)
    hit = _cache.get(key)
    if hit and time.time() - hit[0] < CACHE_TTL_S:
        return JSONResponse({**hit[1], "cached": True})
    report = build_report(appid, n, days)
    _cache[key] = (time.time(), report)
    return JSONResponse({**report, "cached": False})


# Halaman web. Di Vercel, file statis ini disajikan dari CDN, jadi membuka halaman
# tidak perlu membangunkan function Python yang berat.
if hasattr(app, "frontend"):
    app.frontend("/", directory=STATIC_DIR, fallback=None)
else:
    app.mount("/assets", StaticFiles(directory=STATIC_DIR / "assets"), name="assets")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")
