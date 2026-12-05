# Worth Buying Game (LayakBeli)

Menilai apakah sebuah game Steam **layak dibeli** dengan membaca review terbarunya, memakai deep learning.
Final project mata kuliah **COMP6826001 Deep Learning**.

Skor Steam hanya menunjukkan berapa persen orang yang suka, tanpa menjelaskan alasannya. LayakBeli membaca ratusan review sekaligus, lalu memberi:

- **Verdict**: Layak dibeli / Layak, dengan catatan / Pertimbangkan dulu / Tidak disarankan
- **% review yang diprediksi merekomendasikan**, dengan rentang ketidakpastian (MC Dropout)
- **Alasan per aspek**: gameplay, teknis, harga, konten, multiplayer, grafis/audio
- **Kutipan bukti** dari review, dengan kata penentu yang di-highlight

## Hasil

Diuji di **6 game yang tidak pernah dilihat saat training** (7.780 review).

| Model | Macro-F1 | Recall negatif | Aspek F1 | MAE game (pp) | Verdict benar |
|---|---|---|---|---|---|
| **DistilBERT multi-task + focal loss** | **0,889** | 0,908 | 0,652 | **6,2** | 5/6 |
| DistilBERT multi-task + weighted CE | 0,886 | 0,909 | 0,585 | 6,8 | 5/6 |
| DistilBERT multi-task + CE biasa | 0,885 | 0,917 | 0,659 | 7,4 | 5/6 |
| TF-IDF + Logistic Regression | 0,864 | 0,886 | 0,535 | 7,5 | 5/6 |
| BiGRU dari nol | 0,857 | 0,867 | 0,489 | 6,7 | 5/6 |
| DistilBERT, encoder dibekukan | 0,827 | 0,871 | 0,497 | 10,4 | 5/6 |
| TF-IDF + Random Forest | 0,804 | 0,878 | – | 15,4 | 3/6 |

*MAE game: selisih rata-rata antara % rekomendasi prediksi dan % rekomendasi asli per game, dalam poin persen.*

Verdict per game test (model terbaik):

| Game | % rekomendasi asli | % prediksi | Verdict |
|---|---|---|---|
| Hollow Knight | 95,3% | 86,1% | Layak dibeli ✅ |
| Phasmophobia | 86,1% | 76,4% | Layak, dengan catatan ❌ (aslinya Layak dibeli) |
| Battlefield 2042 | 64,6% | 59,9% | Pertimbangkan dulu ✅ |
| Starfield | 59,1% | 52,2% | Pertimbangkan dulu ✅ |
| Madden NFL 24 | 57,8% | 52,8% | Pertimbangkan dulu ✅ |
| Kerbal Space Program 2 | 23,9% | 25,7% | Tidak disarankan ✅ |

## Cara kerja

```mermaid
flowchart LR
    A[Steam API<br/>39 game] --> B[Cleaning +<br/>split cross-game]
    B --> C[Anotasi aspek<br/>manual]
    C --> D[Training<br/>DistilBERT multi-task]
    D --> E[Model terbaik]
    F[Link/appid game] --> G[300 review terbaru]
    G --> E
    E --> H[Verdict + alasan<br/>+ kutipan bukti]
```

Satu encoder DistilBERT dengan dua head:

```
teks review → DistilBERT → mean pooling ─┬→ head sentimen: recommended / not recommended
                                         └→ head aspek: 6 aspek × (tidak dibahas / positif / negatif)
```

- **Loss**: loss sentimen + loss aspek (aspek hanya dari review yang dianotasi).
- **MC Dropout**: prediksi diulang 20× dengan dropout aktif untuk rentang ketidakpastian.
- **Kata penentu**: gradient × input pada embedding.
- **Kutipan bukti**: kalimat review di-cluster dengan embedding encoder (KMeans), lalu diambil kalimat paling representatif.
- **Verdict** mengikuti ambang skor Steam: ≥ 80% Layak dibeli, 70–79% Layak dengan catatan, 40–69% Pertimbangkan dulu, < 40% Tidak disarankan.

## Data

| | |
|---|---|
| Sumber | Steam API `IUserReviewsService/GetAppReviews`, review bahasa Inggris |
| Jumlah | 54.356 review dari 39 game (53.381 setelah cleaning) |
| Label sentimen | Tombol Recommended / Not Recommended di Steam |
| Label aspek | Anotasi manual 1.200 review (1.186 terpakai) |
| Split | Cross-game: 29 game train, 4 game val, 6 game test |

Tiap game diambil maksimal 800 review terbaru (distribusi asli) dan 800 review negatif tambahan supaya kelas negatif cukup untuk training.

## Struktur repo

```
LayakBeli.ipynb                    seluruh pipeline: data prep, model, training, evaluasi, demo
requirements.txt
configs/games.csv                  daftar 39 game
data/raw/                          review hasil scraping + games_meta.csv
data/annotation/aspect_labels.csv  label aspek hasil anotasi manual
```

Folder `data/processed/`, `runs/`, dan `reports/` dibuat otomatis saat notebook dijalankan.

## Cara menjalankan

1. Clone repo:
   ```bash
   git clone https://github.com/KrenosEx/Worth_Buying_Game.git
   cd Worth_Buying_Game
   ```
2. Pakai **Python 3.10–3.12**. Untuk GPU NVIDIA, install PyTorch versi CUDA dulu dari [pytorch.org](https://pytorch.org).
3. Buka `LayakBeli.ipynb` di VS Code atau Jupyter, lalu jalankan semua sel dari atas. Sel pertama menginstall library yang belum ada.
4. Untuk mengecek game lain, isi variabel `GAME` di sel **11b** dengan link store Steam atau appid:
   ```python
   GAME = "https://store.steampowered.com/app/367520/Hollow_Knight/"
   ```

Notebook berjalan di Windows, macOS, dan Linux. GPU dipilih otomatis (CUDA → Apple MPS → CPU).
Training semua eksperimen butuh sekitar **2 jam di GPU NVIDIA**, dan jauh lebih lama di CPU atau Mac.

## Keterbatasan

- Hasil eksperimen dari satu seed; selisih antar variasi DistilBERT (≤ 0,004 macro-F1) belum bisa dianggap signifikan.
- Data training diperkaya review negatif, sehingga model cenderung meremehkan % rekomendasi di game yang sangat disukai.
- Untuk deteksi aspek, model belum mengalahkan leksikon kata kunci (0,659 vs 0,693). Data aspek sedikit, dan anotasi berangkat dari draft kata kunci.
- Hanya review bahasa Inggris dari 39 game populer yang dipilih manual.

## Teknologi

Python · PyTorch · Hugging Face Transformers (DistilBERT) · scikit-learn · pandas · matplotlib · Steam Web API
