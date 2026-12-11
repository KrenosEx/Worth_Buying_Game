# SteamJudge (web)

Website dari model LayakBeli: paste link game Steam, server mengambil review terbarunya lewat Steam API, lalu model DistilBERT multi-task memberi verdict, alasan per aspek, dan kutipan bukti. Latar dan gauge dirender dengan WebGPU ([vgpu](https://github.com/vercel-labs/vgpu)), dengan cadangan CSS untuk browser tanpa WebGPU.

## Isi folder

```
app.py              FastAPI: /api/analyze, /api/health + halaman web
layakbeli_core.py   kode dari notebook (Steam API, model, explainability)
model_fetch.py      unduh model dari GitHub Release kalau folder model/ kosong
fetch_model.py      build step Vercel (unduh model ke ./model)
static/             frontend hasil build
frontend/           source frontend (Vite + vgpu)
pyproject.toml      dependency (torch versi CPU) + build step Vercel
vercel.json         durasi maksimal function 300 detik
```

Model (±245 MB) tidak disimpan di repo. File `steamjudge-model.zip` (isi: `encoder/`, `head.pt`, `model_config.json`) diunggah sebagai GitHub Release dengan tag `model-v1`, dan diunduh otomatis saat build:

```
https://github.com/KrenosEx/Worth_Buying_Game/releases/download/model-v1/steamjudge-model.zip
```

Kalau lokasinya beda, set environment variable `MODEL_URL` di Vercel.

## Deploy ke Vercel

1. Buka vercel.com, login pakai GitHub.
2. **Add New → Project**, pilih repo `Worth_Buying_Game`, klik **Import**.
3. Di **Root Directory** pilih `web`. Framework terdeteksi sebagai **FastAPI**.
4. Klik **Deploy**. Build pertama sekitar 5–10 menit (install torch + unduh model).

Kalau build gagal karena ukuran function lebih dari 500 MB: buka **Settings → Environment Variables**, tambah `VERCEL_SUPPORT_LARGE_FUNCTIONS` = `1`, lalu **Redeploy**.

Catatan:
- Paket gratis (Hobby): 1 vCPU, 2 GB RAM, maksimal 300 detik per request. Satu analisis 200 review butuh ±30 detik.
- Setelah lama tidak dipakai, request pertama lebih lama (function harus memuat torch dan model).
- Hasil per game di-cache 1 jam selama instance masih hidup.

## Jalankan lokal

```
pip install fastapi uvicorn torch "transformers>=5,<6" safetensors numpy pandas scikit-learn requests
python -m uvicorn app:app --port 7860
```

Buka http://localhost:7860. Kalau folder `model/` kosong, model diunduh otomatis ke folder temp.

## Mengubah tampilan

```
cd frontend
npm install
npm run dev      # /api diteruskan ke localhost:7860
npm run build    # hasil build masuk ke ../static
```
