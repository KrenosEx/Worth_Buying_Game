"""LayakBeli core: kode inferensi yang diambil dari LayakBeli.ipynb (bagian 1, 2, 5, 7).

Dipakai oleh app.py. Kode training dan eksperimen tetap di notebook.
"""
import os
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import contextlib, json, math, re, time
from collections import Counter
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

SEED = 42

# Label sentimen review (dari tombol Recommended / Not Recommended di Steam)
SENTIMENT_CLASSES = ["not_recommended", "recommended"]  # 0, 1

# 6 aspek yang relevan untuk keputusan "layak dibeli?"
ASPECTS = ["gameplay", "technical", "price_value", "content", "multiplayer", "presentation"]
ASPECT_NAMES_ID = {
    "gameplay": "Gameplay",
    "technical": "Teknis (bug/performa/server)",
    "price_value": "Harga & value",
    "content": "Konten & cerita",
    "multiplayer": "Multiplayer & komunitas",
    "presentation": "Grafis & audio",
}
# Kelas per aspek: tidak disebut / disebut positif / disebut negatif
ASPECT_CLASSES = ["none", "pos", "neg"]  # 0, 1, 2
IGNORE_INDEX = -100  # untuk review yang belum dianotasi aspeknya

# Fitur metadata untuk eksperimen fusion teks + metadata
META_FEATURES = [
    "log_playtime_h",        # log1p(jam main saat menulis review)
    "log_playtime_total_h",  # log1p(total jam main author di game ini)
    "log_num_reviews",       # log1p(jumlah review yang pernah ditulis author)
    "received_for_free",     # 0/1
    "early_access",          # 0/1 ditulis saat early access
]

# Aturan verdict mengikuti ambang skor Steam
# (>=80% Very Positive, 70-79% Mostly Positive, 40-69% Mixed, <40% Negative)
VERDICT_RULES = [
    (0.80, "Layak dibeli"),
    (0.70, "Layak, dengan catatan"),
    (0.40, "Pertimbangkan dulu"),
    (0.00, "Tidak disarankan"),
]
MIN_REVIEWS_FOR_VERDICT = 30


# ==================== text_utils (sel 7 notebook) ====================
import re

BBCODE = re.compile(
    r"\[/?(?:h[1-6]|b|i|u|s|strike|spoiler|noparse|hr|list|olist|\*|quote|code|table|tr|th|td|url|img)(?:=[^\]]*)?\]",
    re.IGNORECASE,
)
URL = re.compile(r"https?://\S+|www\.\S+")
WS = re.compile(r"\s+")
REPEAT = re.compile(r"(.)\1{4,}")  # "goooooood" -> "goood" (maks 3 huruf berulang)
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
TOKEN = re.compile(r"[a-z0-9']+|[^\sa-z0-9]", re.IGNORECASE)


def clean_text(text) -> str:
    """Hapus BBCode Steam, URL, karakter berulang ekstrem, dan spasi berlebih. Emoji dipertahankan."""
    if text is None:
        return ""
    t = str(text)
    if t.lower() in {"nan", "none"}:
        return ""
    t = BBCODE.sub(" ", t)
    t = URL.sub(" ", t)
    t = REPEAT.sub(lambda m: m.group(1) * 3, t)
    return WS.sub(" ", t).strip()


def is_ascii_art(text: str) -> bool:
    """Review berisi gambar ASCII/braille (umum di Steam) -> rasio huruf/angka sangat rendah."""
    if len(text) < 40:
        return False
    alnum = sum(ch.isalnum() and ch.isascii() for ch in text)
    return alnum / len(text) < 0.35


def word_count(text: str) -> int:
    return len(re.findall(r"\w+", text))


def simple_tokenize(text: str) -> list[str]:
    """Tokenizer word-level untuk baseline BiGRU (lowercase, tanda baca/emoji jadi token sendiri)."""
    return TOKEN.findall(text.lower())


def split_sentences(text: str, min_words: int = 3, max_chars: int = 300) -> list[str]:
    """Pecah review jadi kalimat untuk ekstraksi bukti (evidence)."""
    out = []
    for s in SENT_SPLIT.split(text or ""):
        s = s.strip(" -*•")
        if word_count(s) >= min_words:
            out.append(s[:max_chars])
    return out


# ==================== metrics (sel 27 notebook) ====================
def verdict_from_rate(rate: float, n: int | None = None) -> str:
    if n is not None and n < MIN_REVIEWS_FOR_VERDICT:
        return "Data terlalu sedikit"
    for thr, name in VERDICT_RULES:
        if rate >= thr:
            return name
    return VERDICT_RULES[-1][1]


# ==================== aspects (sel 8 notebook) ====================
import re
from pathlib import Path

import numpy as np
import pandas as pd

# Kata kunci per aspek (Inggris + sedikit Indonesia). Silakan ditambah.
LEXICON = {
    "gameplay": [
        "gameplay", "mechanic", "mechanics", "combat", "controls", "control", "gunplay", "puzzle", "puzzles",
        "difficulty", "grind", "grindy", "boring", "repetitive", "addictive", "fun", "loop", "movement",
        "seru", "gameplaynya", "membosankan", "bosen", "bosan", "kontrol",
    ],
    "technical": [
        "bug", "bugs", "buggy", "glitch", "glitches", "glitchy", "crash", "crashes", "crashing", "crashed",
        "lag", "laggy", "lags", "fps", "framerate", "stutter", "stuttering", "optimization", "optimized",
        "unoptimized", "optimised", "performance", "freeze", "freezes", "broken", "server", "servers",
        "disconnect", "disconnects", "desync", "anticheat", "anti-cheat", "launcher", "loading",
        "ngebug", "ngelag", "nge-lag", "patah-patah", "optimisasi",
    ],
    "price_value": [
        "price", "priced", "overpriced", "worth", "money", "cheap", "expensive", "refund", "refunded",
        "sale", "discount", "$", "dollar", "dollars", "microtransaction", "microtransactions", "mtx",
        "dlc", "p2w", "pay to win", "pay-to-win", "battle pass", "battlepass", "value", "full price",
        "harga", "mahal", "murah", "diskon", "duit",
    ],
    "content": [
        "content", "story", "lore", "plot", "ending", "quest", "quests", "levels", "maps", "map",
        "replay", "replayability", "replayable", "endgame", "hours", "short", "length", "update", "updates",
        "characters", "character", "missions", "dialogue",
        "cerita", "konten", "tamat", "alur",
    ],
    "multiplayer": [
        "multiplayer", "co-op", "coop", "friends", "friend", "online", "pvp", "matchmaking", "teammates",
        "team", "community", "toxic", "cheater", "cheaters", "hacker", "hackers", "solo", "players",
        "proximity chat", "voice chat", "squad", "lobby",
        "mabar", "teman", "temen",
    ],
    "presentation": [
        "graphics", "graphic", "visuals", "visual", "art", "artstyle", "art style", "sound", "sounds",
        "music", "soundtrack", "audio", "atmosphere", "atmospheric", "voice acting", "animation",
        "animations", "beautiful", "ugly", "gorgeous", "textures",
        "grafik", "grafis", "suara", "musik", "atmosfer",
    ],
}

# Kata yang hampir selalu bernada negatif untuk aspeknya (dipakai untuk draft polaritas)
NEGATIVE_CUES = {
    "technical": {"bug", "bugs", "buggy", "glitch", "glitches", "glitchy", "crash", "crashes", "crashing",
                  "crashed", "lag", "laggy", "lags", "stutter", "stuttering", "unoptimized", "freeze",
                  "freezes", "broken", "disconnect", "disconnects", "desync", "ngebug", "ngelag", "patah-patah"},
    "price_value": {"overpriced", "expensive", "refund", "refunded", "microtransaction", "microtransactions",
                    "mtx", "p2w", "pay to win", "pay-to-win", "mahal"},
    "gameplay": {"boring", "repetitive", "grindy", "membosankan", "bosen", "bosan"},
    "multiplayer": {"toxic", "cheater", "cheaters", "hacker", "hackers"},
    "presentation": {"ugly"},
    "content": {"short"},
}


def _pattern(words):
    parts = []
    for w in sorted(words, key=len, reverse=True):
        esc = re.escape(w)
        parts.append(esc if not w[0].isalnum() else rf"\b{esc}\b")
    return re.compile("|".join(parts), re.IGNORECASE)


_PATTERNS = {a: _pattern(ws) for a, ws in LEXICON.items()}
_NEG_PATTERNS = {a: _pattern(ws) for a, ws in NEGATIVE_CUES.items()}


def lexicon_aspects(text: str, review_positive: bool | None = None) -> list[int]:
    """Prediksi aspek berbasis kata kunci -> list kelas (0 none, 1 pos, 2 neg) sepanjang ASPECTS.

    Polaritas: kata negatif khusus aspek -> neg; selain itu ikut label review (kalau diketahui), default pos.
    """
    out = []
    for a in ASPECTS:
        if not _PATTERNS[a].search(text or ""):
            out.append(0)
        elif a in _NEG_PATTERNS and _NEG_PATTERNS[a].search(text):
            out.append(2)
        elif review_positive is False:
            out.append(2)
        else:
            out.append(1)
    return out


# ---------- membaca file anotasi ----------
_VALUE_MAP = {
    "": 0, "0": 0, "none": 0, "n": 0, "nan": 0,
    "1": 1, "pos": 1, "p": 1, "+": 1, "positif": 1,
    "2": 2, "neg": 2, "-": 2, "negatif": 2,
}
_DONE = {"1", "y", "yes", "ya", "true", "done", "v", "x"}


def _norm(v) -> int:
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return 0
    s = str(v).strip().lower()
    if s.endswith(".0"):
        s = s[:-2]
    if s not in _VALUE_MAP:
        raise ValueError(f"Nilai aspek tidak dikenal: {v!r} (pakai kosong/pos/neg)")
    return _VALUE_MAP[s]


def load_aspect_labels(path: str | Path) -> pd.DataFrame:
    """Baca file anotasi (xlsx/csv). Hanya baris dengan kolom `annotated` terisi (1/ya) yang dipakai.

    Output: recommendationid + kolom asp_<aspek> berisi 0/1/2.
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, sheet_name=0, dtype={"recommendationid": str})
    else:
        df = pd.read_csv(path, dtype={"recommendationid": str})
    if "annotated" not in df.columns:
        raise ValueError("File anotasi butuh kolom 'annotated' (isi 1 untuk baris yang sudah dicek)")
    done = df["annotated"].astype(str).str.strip().str.lower().str.replace(".0", "", regex=False).isin(_DONE)
    df = df.loc[done].copy()
    out = pd.DataFrame({"recommendationid": df["recommendationid"].astype(str)})
    for a in ASPECTS:
        col = a if a in df.columns else f"asp_{a}"
        out[f"asp_{a}"] = df[col].map(_norm).astype(int)
    return out.drop_duplicates("recommendationid")


def aspect_matrix(df: pd.DataFrame) -> np.ndarray:
    """Ambil matriks label aspek (N, n_aspek); baris tanpa anotasi = IGNORE_INDEX."""
    cols = [f"asp_{a}" for a in ASPECTS]
    if not all(c in df.columns for c in cols):
        return np.full((len(df), len(ASPECTS)), IGNORE_INDEX, dtype=np.int64)
    return df[cols].fillna(IGNORE_INDEX).astype(np.int64).to_numpy()


# ==================== steam_api (sel 10 notebook) ====================
import json
import re
import time
from typing import Iterable

import pandas as pd
import requests

REVIEWS_URL = "https://api.steampowered.com/IUserReviewsService/GetAppReviews/v1/"
DETAILS_URL = "https://store.steampowered.com/api/appdetails"
# Enum GetAppReviews (dokumentasi Steamworks IUserReviewsService)
FILTERS = {"helpful": 0, "recent": 1, "updated": 2, "funny": 3}
REVIEW_TYPES = {"all": 0, "positive": 1, "negative": 2}
PURCHASE_TYPES = {"steam": 0, "all": 1, "non_steam": 2}
HEADERS = {"User-Agent": "LayakBeli/1.0 (student deep learning project)"}
# Dipakai kalau respons pertama bukan JSON (beberapa endpoint Steam pilih-pilih header)
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/130.0 Safari/537.36",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "Accept-Language": "en-US,en;q=0.9",
}


class SteamResponseError(RuntimeError):
    """Steam membalas, tapi isinya bukan JSON yang bisa dipakai."""


def parse_appid(text: str | int) -> int:
    """Terima appid ('1966720') atau link store ('https://store.steampowered.com/app/1966720/...')."""
    s = str(text).strip()
    if s.isdigit():
        return int(s)
    m = re.search(r"/app/(\d+)", s)
    if m:
        return int(m.group(1))
    raise ValueError(f"Tidak bisa membaca appid dari: {text!r}")


def _describe(r: requests.Response) -> str:
    body = (r.text or "")[:200].replace("\n", " ")
    redirects = " -> ".join(str(h.status_code) for h in r.history)
    return (f"HTTP {r.status_code}{' (redirect ' + redirects + ')' if redirects else ''}, "
            f"content-type={r.headers.get('content-type')}, url={r.url}, isi={body!r}")


def _get(url: str, params: dict, retries: int = 4, timeout: int = 30) -> dict:
    """GET + parse JSON. Percobaan pertama pakai header project, berikutnya header browser.
    Kalau tetap gagal, error-nya menyebut status, URL, dan potongan isi respons supaya mudah dilacak."""
    last = "tidak ada respons"
    for attempt in range(retries):
        headers = HEADERS if attempt == 0 else BROWSER_HEADERS
        try:
            r = requests.get(url, params=params, headers=headers, timeout=timeout)
        except requests.RequestException as e:
            last = f"koneksi gagal: {e}"
            time.sleep(2 * (attempt + 1))
            continue
        if r.status_code == 429:  # rate limit
            last = _describe(r)
            time.sleep(10 * (attempt + 1))
            continue
        if r.ok:
            try:
                return r.json()
            except ValueError:
                pass
        last = _describe(r)
        time.sleep(2 * (attempt + 1))
    raise SteamResponseError(f"Steam tidak mengembalikan JSON setelah {retries} percobaan. Respons terakhir: {last}")


def get_app_details(appid: int) -> dict:
    """Nama + genre game. Mengembalikan dict kosong kalau gagal."""
    try:
        data = _get(DETAILS_URL, {"appids": appid, "l": "english"})
        entry = data.get(str(appid), {})
        if not entry.get("success"):
            return {"appid": appid}
        d = entry["data"]
        return {
            "appid": appid,
            "name": d.get("name"),
            "genres": ", ".join(g["description"] for g in d.get("genres", [])),
            "is_free": d.get("is_free"),
            "release_date": (d.get("release_date") or {}).get("date"),
        }
    except Exception:
        return {"appid": appid}


def fetch_reviews(
    appid: int,
    max_reviews: int = 1000,
    review_type: str = "all",          # all | positive | negative
    language: str = "english",         # english | indonesian | all | ...
    filter_: str = "recent",           # recent | updated | all (all = urut helpfulness)
    min_timestamp: int | None = None,  # berhenti kalau review lebih lama dari ini (filter recent)
    sleep: float = 1.0,
    progress: bool = False,
) -> tuple[list[dict], dict]:
    """Ambil review dengan paginasi cursor. Mengembalikan (list review mentah, query_summary)."""
    query = {
        "appid": int(appid),
        "filter": FILTERS.get(filter_, FILTERS["recent"]),
        "languages": [language],
        "review_type": REVIEW_TYPES[review_type],
        "purchase_type": PURCHASE_TYPES["all"],
        "num_per_page": 100,
        "cursor": "*",
    }
    if query["filter"] == FILTERS["helpful"]:
        query["day_range"] = 0  # tanpa batas hari
    reviews, seen, summary = [], set(), {}
    prev_cursor = None
    while len(reviews) < max_reviews:
        raw = _get(REVIEWS_URL, {"input_json": json.dumps(query)})
        data = raw.get("response", raw) if isinstance(raw, dict) else {}
        if not data:
            break
        qs = data.get("query_summary") or {}
        if not summary and "review_score_desc" in qs:
            summary = qs
        batch = data.get("reviews", [])
        if not batch:
            break
        stop = False
        for r in batch:
            if r["recommendationid"] in seen:
                continue
            if min_timestamp and r.get("timestamp_created", 0) < min_timestamp:
                stop = True
                break
            seen.add(r["recommendationid"])
            reviews.append(r)
            if len(reviews) >= max_reviews:
                break
        if progress:
            print(f"  appid={appid} type={review_type}: {len(reviews)} review", end="\r")
        cursor = data.get("cursor")
        if stop or not cursor or cursor == prev_cursor:
            break
        prev_cursor = cursor
        query["cursor"] = cursor
        time.sleep(sleep)
    if progress:
        print()
    return reviews, summary


def reviews_to_df(reviews: Iterable[dict], appid: int, game: str | None = None,
                  sample_source: str = "recent_all") -> pd.DataFrame:
    """Flatten JSON review Steam (termasuk field author) jadi DataFrame."""
    rows = []
    for r in reviews:
        a = r.get("author", {}) or {}
        rows.append({
            "recommendationid": str(r.get("recommendationid")),
            "appid": appid,
            "game": game,
            "language": r.get("language"),
            "review": r.get("review", ""),
            "voted_up": bool(r.get("voted_up")),
            "timestamp_created": r.get("timestamp_created"),
            "timestamp_updated": r.get("timestamp_updated"),
            "votes_up": r.get("votes_up", 0),
            "votes_funny": r.get("votes_funny", 0),
            "weighted_vote_score": float(r.get("weighted_vote_score", 0) or 0),
            "comment_count": r.get("comment_count", 0),
            "steam_purchase": bool(r.get("steam_purchase")),
            "received_for_free": bool(r.get("received_for_free")),
            "written_during_early_access": bool(r.get("written_during_early_access")),
            "author_steamid": a.get("steamid"),
            # num_games_owned tidak lagi dikirim API baru -> kosong (NaN) untuk data baru
            "author_num_games_owned": a.get("num_games_owned"),
            "author_num_reviews": a.get("num_reviews", 0),
            "author_playtime_forever": a.get("playtime_forever", 0),
            "author_playtime_at_review": a.get("playtime_at_review", a.get("playtime_forever", 0)),
            "refunded": bool(r.get("refunded")),
            "primarily_steam_deck": bool(r.get("primarily_steam_deck")),
            "sample_source": sample_source,
        })
    return pd.DataFrame(rows)


# ==================== datasets (sel 24 notebook) ====================
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


# ---------------- encoder teks ----------------
class WordVocab:
    """Vocabulary word-level untuk baseline BiGRU (dibangun dari data train saja)."""
    PAD, UNK = "<pad>", "<unk>"

    def __init__(self, itos: list[str]):
        self.itos = itos
        self.stoi = {w: i for i, w in enumerate(itos)}

    @classmethod
    def build(cls, texts, min_freq: int = 2, max_size: int = 30000):
        cnt = Counter(tok for t in texts for tok in simple_tokenize(t))
        words = [w for w, c in cnt.most_common(max_size) if c >= min_freq]
        return cls([cls.PAD, cls.UNK] + words)

    def __len__(self):
        return len(self.itos)

    def save(self, path):
        Path(path).write_text(json.dumps(self.itos, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))


class TextEncoder:
    """Satu antarmuka untuk WordVocab (BiGRU) dan tokenizer HuggingFace (Transformer)."""

    def __init__(self, kind: str, vocab: WordVocab | None = None, tokenizer=None, max_len: int = 256):
        self.kind, self.vocab, self.tokenizer, self.max_len = kind, vocab, tokenizer, max_len

    @property
    def pad_id(self) -> int:
        return 0 if self.kind == "word" else (self.tokenizer.pad_token_id or 0)

    def encode(self, texts: list[str]) -> list[list[int]]:
        if self.kind == "word":
            unk = self.vocab.stoi[WordVocab.UNK]
            out = []
            for t in texts:
                ids = [self.vocab.stoi.get(tok, unk) for tok in simple_tokenize(t)][: self.max_len]
                out.append(ids or [unk])
            return out
        enc = self.tokenizer(list(texts), truncation=True, max_length=self.max_len)
        return enc["input_ids"]

    def tokens(self, ids: list[int]) -> list[str]:
        if self.kind == "word":
            return [self.vocab.itos[i] for i in ids]
        return self.tokenizer.convert_ids_to_tokens(ids)

    def special_mask(self, ids: list[int]) -> list[bool]:
        if self.kind == "word":
            return [False] * len(ids)
        special = set(self.tokenizer.all_special_ids)
        return [i in special for i in ids]


# ---------------- metadata ----------------
def raw_meta(df: pd.DataFrame) -> np.ndarray:
    """Fitur metadata mentah (urutan = META_FEATURES). Kolom yang tidak ada diisi NaN."""
    def col(name):
        return pd.to_numeric(df[name], errors="coerce") if name in df.columns else pd.Series(np.nan, index=df.index)
    feats = np.stack([
        np.log1p(col("playtime_at_review_h").clip(lower=0)),
        np.log1p(col("playtime_forever_h").clip(lower=0)),
        np.log1p(col("author_num_reviews").clip(lower=0)),
        col("received_for_free"),
        col("written_during_early_access"),
    ], axis=1).astype(np.float32)
    assert feats.shape[1] == len(META_FEATURES)
    return feats


class MetaScaler:
    def __init__(self, mean=None, std=None):
        self.mean = None if mean is None else np.asarray(mean, dtype=np.float32)
        self.std = None if std is None else np.asarray(std, dtype=np.float32)

    def fit(self, x):
        self.mean = np.nanmean(x, axis=0)
        self.std = np.nanstd(x, axis=0) + 1e-6
        return self

    def transform(self, x):
        z = (x - self.mean) / self.std
        return np.nan_to_num(z, nan=0.0).astype(np.float32)  # tidak ada metadata -> rata-rata train

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


# ---------------- dataset ----------------
class ReviewDataset(Dataset):
    def __init__(self, df: pd.DataFrame, encoder: TextEncoder, meta_scaler: MetaScaler | None = None):
        self.ids = encoder.encode(df["review"].astype(str).tolist())
        self.labels = df["label"].astype(int).to_numpy() if "label" in df.columns else np.zeros(len(df), int)
        self.aspects = aspect_matrix(df)
        self.meta = meta_scaler.transform(raw_meta(df)) if meta_scaler else np.zeros((len(df), 0), np.float32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], self.labels[i], self.aspects[i], self.meta[i]


def make_collate(pad_id: int):
    def collate(batch):
        ids, labels, aspects, meta = zip(*batch)
        L = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), L), pad_id, dtype=torch.long)
        mask = torch.zeros((len(ids), L), dtype=torch.long)
        for i, x in enumerate(ids):
            input_ids[i, : len(x)] = torch.tensor(x, dtype=torch.long)
            mask[i, : len(x)] = 1
        return {
            "input_ids": input_ids,
            "attention_mask": mask,
            "labels": torch.tensor(np.array(labels), dtype=torch.long),
            "aspects": torch.tensor(np.stack(aspects), dtype=torch.long),
            "meta": torch.tensor(np.stack(meta), dtype=torch.float32),
        }
    return collate


# ==================== models (sel 25 notebook) ====================
import json
from pathlib import Path

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence


class MultiTaskHead(nn.Module):
    def __init__(self, in_dim: int, meta_dim: int = 0, dropout: float = 0.2,
                 n_aspects: int = len(ASPECTS), n_aspect_classes: int = len(ASPECT_CLASSES)):
        super().__init__()
        self.n_aspects, self.n_aspect_classes = n_aspects, n_aspect_classes
        self.meta_mlp = nn.Sequential(nn.Linear(meta_dim, 32), nn.ReLU()) if meta_dim else None
        d = in_dim + (32 if meta_dim else 0)
        self.dropout = nn.Dropout(dropout)
        self.sentiment = nn.Linear(d, 2)
        self.aspect = nn.Linear(d, n_aspects * n_aspect_classes)

    def forward(self, h, meta=None):
        if self.meta_mlp is not None:
            h = torch.cat([h, self.meta_mlp(meta)], dim=-1)
        h = self.dropout(h)
        return self.sentiment(h), self.aspect(h).view(h.size(0), self.n_aspects, self.n_aspect_classes)


def masked_mean(x, mask):
    m = mask.unsqueeze(-1).to(x.dtype)
    return (x * m).sum(1) / m.sum(1).clamp(min=1.0)


class BiGRUModel(nn.Module):
    def __init__(self, vocab_size, emb_dim=200, hidden=128, layers=1, dropout=0.3, meta_dim=0):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.emb_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(emb_dim, hidden, num_layers=layers, batch_first=True, bidirectional=True,
                          dropout=dropout if layers > 1 else 0.0)
        self.head = MultiTaskHead(4 * hidden, meta_dim, dropout)

    def embed(self, input_ids):
        return self.emb(input_ids)

    def encode(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        x = self.emb_dropout(inputs_embeds if inputs_embeds is not None else self.emb(input_ids))
        lengths = attention_mask.sum(1).clamp(min=1).cpu()
        packed = pack_padded_sequence(x, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.size(1))
        mean = masked_mean(out, attention_mask)
        mx = out.masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4).max(dim=1).values
        return torch.cat([mean, mx], dim=-1)

    def forward(self, input_ids=None, attention_mask=None, meta=None, inputs_embeds=None, return_pooled=False):
        pooled = self.encode(input_ids, attention_mask, inputs_embeds)
        sent, asp = self.head(pooled, meta)
        return (sent, asp, pooled) if return_pooled else (sent, asp)


class TransformerModel(nn.Module):
    def __init__(self, name_or_path: str, meta_dim=0, dropout=0.1, freeze_encoder=False):
        super().__init__()
        from transformers import AutoModel
        self.encoder = AutoModel.from_pretrained(name_or_path)
        if freeze_encoder:
            for p in self.encoder.parameters():
                p.requires_grad = False
        self.head = MultiTaskHead(self.encoder.config.hidden_size, meta_dim, dropout)

    def embed(self, input_ids):
        return self.encoder.get_input_embeddings()(input_ids)

    def encode(self, input_ids=None, attention_mask=None, inputs_embeds=None):
        if inputs_embeds is not None:
            out = self.encoder(inputs_embeds=inputs_embeds, attention_mask=attention_mask)
        else:
            out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return masked_mean(out.last_hidden_state, attention_mask)

    def forward(self, input_ids=None, attention_mask=None, meta=None, inputs_embeds=None, return_pooled=False):
        pooled = self.encode(input_ids, attention_mask, inputs_embeds)
        sent, asp = self.head(pooled, meta)
        return (sent, asp, pooled) if return_pooled else (sent, asp)


def count_params(model) -> dict:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}


# ---------------- simpan & muat ----------------
def save_model(model, encoder: TextEncoder, cfg: dict, run_dir: Path):
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if cfg["model_type"] == "transformer":
        model.encoder.save_pretrained(run_dir / "encoder")
        encoder.tokenizer.save_pretrained(run_dir / "encoder")
        torch.save(model.head.state_dict(), run_dir / "head.pt")
    else:
        torch.save(model.state_dict(), run_dir / "model.pt")
        encoder.vocab.save(run_dir / "vocab.json")
    (run_dir / "model_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")


def load_model(run_dir, device="cpu"):
    """Muat model terlatih -> (model, encoder, cfg, meta_scaler atau None)."""
    run_dir = Path(run_dir)
    cfg = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    meta_dim = cfg.get("meta_dim", 0)
    if cfg["model_type"] == "transformer":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(run_dir / "encoder")
        model = TransformerModel(str(run_dir / "encoder"), meta_dim, cfg["dropout"])
        model.head.load_state_dict(torch.load(run_dir / "head.pt", map_location="cpu"))
        encoder = TextEncoder("hf", tokenizer=tok, max_len=cfg["max_len"])
    else:
        vocab = WordVocab.load(run_dir / "vocab.json")
        model = BiGRUModel(len(vocab), cfg["emb_dim"], cfg["hidden"], cfg["gru_layers"], cfg["dropout"], meta_dim)
        model.load_state_dict(torch.load(run_dir / "model.pt", map_location="cpu"))
        encoder = TextEncoder("word", vocab=vocab, max_len=cfg["max_len"])
    scaler = MetaScaler(**cfg["meta_scaler"]) if meta_dim else None
    return model.to(device).eval(), encoder, cfg, scaler


def pick_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ==================== evaluate (sel 30 notebook) ====================
def enable_mc_dropout(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.train()


@torch.no_grad()
def predict(model, encoder, df: pd.DataFrame, device, meta_scaler=None, batch_size=64,
            mc_samples: int = 0, return_embeddings: bool = False) -> dict:
    """Prediksi semua review.

    mc_samples > 0 -> MC Dropout: dropout tetap aktif dan prediksi diulang mc_samples kali;
    hasil = rata-rata, plus standar deviasi sebagai ukuran ketidakpastian.
    """
    device = torch.device(device)
    ds = ReviewDataset(df, encoder, meta_scaler)
    dl = DataLoader(ds, batch_size, shuffle=False, collate_fn=make_collate(encoder.pad_id))
    use_meta = meta_scaler is not None
    passes = max(1, mc_samples)
    pos_all, asp_all, emb = [], [], []
    for t in range(passes):
        if mc_samples > 0:
            enable_mc_dropout(model)
        else:
            model.eval()
        pos_t, asp_t = [], []
        for batch in dl:
            batch = {k: v.to(device) for k, v in batch.items()}
            sent, asp, pooled = model(batch["input_ids"], batch["attention_mask"],
                                      batch["meta"] if use_meta else None, return_pooled=True)
            pos_t.append(torch.softmax(sent.float(), -1)[:, 1].cpu().numpy())
            asp_t.append(torch.softmax(asp.float(), -1).cpu().numpy())
            if return_embeddings and t == 0:
                emb.append(pooled.float().cpu().numpy())
        pos_all.append(np.concatenate(pos_t))
        asp_all.append(np.concatenate(asp_t))
    model.eval()
    pos_all, asp_all = np.stack(pos_all), np.stack(asp_all)
    out = {
        "prob_pos": pos_all.mean(0),
        "prob_pos_std": pos_all.std(0) if mc_samples > 0 else np.zeros(len(df)),
        "aspect_probs": asp_all.mean(0),          # (N, A, 3)
        "mc_pos_samples": pos_all if mc_samples > 0 else None,  # (T, N)
    }
    if return_embeddings:
        out["embeddings"] = np.concatenate(emb)
    return out


# ==================== explain (sel 33 notebook) ====================
import contextlib

import numpy as np
import pandas as pd
import torch
from sklearn.cluster import KMeans


# ---------------- 1. kata penentu ----------------
def _merge_subwords(tokens, scores, special):
    wordpiece = any(t.startswith("##") for t in tokens)
    prefix_scheme = not wordpiece and any(t.startswith(("Ġ", "▁")) for t in tokens)
    words = []
    for tok, s, sp in zip(tokens, scores, special):
        if sp:
            continue
        if wordpiece and tok.startswith("##") and words:
            words[-1][0] += tok[2:]
            words[-1][1] += s
        elif prefix_scheme and words and not tok.startswith(("Ġ", "▁")):
            words[-1][0] += tok
            words[-1][1] += s
        else:
            words.append([tok.lstrip("Ġ▁"), s])
    return [(w, float(s)) for w, s in words if w]


def _word_spans(encoder, text: str, ids: list[int], attr: np.ndarray):
    """Kelompokkan skor token jadi skor per kata + posisi (start, end) di teks asli."""
    if encoder.kind == "word":
        spans = [(m.start(), m.end()) for m in TOKEN.finditer(text)][: len(ids)]
        if len(spans) == len(ids):
            return [(s, e, float(a)) for (s, e), a in zip(spans, attr)]
        return None
    tok = encoder.tokenizer
    if not getattr(tok, "is_fast", False):
        return None
    enc = tok(text, truncation=True, max_length=encoder.max_len, return_offsets_mapping=True)
    if enc["input_ids"] != ids:
        return None
    words: dict[int, list] = {}
    for i, (wid, (s, e)) in enumerate(zip(enc.word_ids(), enc["offset_mapping"])):
        if wid is None or e <= s:
            continue
        w = words.setdefault(wid, [s, e, 0.0])
        w[0], w[1], w[2] = min(w[0], s), max(w[1], e), w[2] + float(attr[i])
    return sorted(words.values())


def token_importance(model, encoder, text: str, device, meta: torch.Tensor | None = None,
                     aspect: str | None = None, polarity: int = 2) -> list[tuple[str, float]]:
    """Skor kontribusi tiap kata (gradient x input pada embedding), dinormalisasi ke [-1, 1].

    Output: potongan teks asli berurutan [(teks, skor), ...] termasuk spasi/tanda baca (skor 0),
    jadi kalau digabung ''.join(...) hasilnya = teks asli.
    aspect=None -> target = logit(recommended) - logit(not recommended); skor positif = mendorong ke "recommended".
    aspect='technical', polarity=2 -> target = logit(technical=neg) - logit(technical=none).
    """
    device = torch.device(device)
    ids = encoder.encode([text])[0]
    input_ids = torch.tensor([ids], device=device)
    mask = torch.ones_like(input_ids)
    model.eval()
    ctx = torch.backends.cudnn.flags(enabled=False) if device.type == "cuda" else contextlib.nullcontext()
    with ctx, torch.enable_grad():
        emb = model.embed(input_ids).detach().requires_grad_(True)
        sent, asp = model(attention_mask=mask, meta=meta, inputs_embeds=emb)
        if aspect is None:
            target = sent[0, 1] - sent[0, 0]
        else:
            j = ASPECTS.index(aspect)
            target = asp[0, j, polarity] - asp[0, j, 0]
        target.backward()
    attr = (emb.grad * emb).sum(-1)[0].detach().float().cpu().numpy()
    model.zero_grad(set_to_none=True)

    spans = _word_spans(encoder, text, ids, attr)
    if spans is None:  # fallback: gabung subword tanpa posisi asli
        words = _merge_subwords(encoder.tokens(ids), attr, encoder.special_mask(ids))
        m = max((abs(s) for _, s in words), default=0) or 1.0
        out = []
        for i, (w, s) in enumerate(words):
            out += ([(" ", 0.0)] if i else []) + [(w, s / m)]
        return out
    m = max((abs(s) for _, _, s in spans), default=0) or 1.0
    out, pos = [], 0
    for s, e, score in spans:
        if s > pos:
            out.append((text[pos:s], 0.0))
        out.append((text[s:e], score / m))
        pos = e
    if pos < len(text):
        out.append((text[pos:], 0.0))
    return out


def top_words(pairs, k: int = 5, sign: int = 1) -> list[str]:
    """Kata dengan kontribusi terbesar ke arah tertentu (sign=1 positif, -1 negatif)."""
    cand = [(w.strip(), s) for w, s in pairs if w.strip() and any(ch.isalnum() for ch in w)]
    return [w for w, s in sorted(cand, key=lambda x: -sign * x[1])[:k] if sign * s > 0]


# ---------------- 2. kutipan bukti ----------------
def cluster_evidence(sent_df: pd.DataFrame, emb: np.ndarray, aspect: str, polarity: int,
                     max_clusters: int = 3, min_size: int = 2) -> list[dict]:
    """Kelompokkan kalimat yang diprediksi (aspek, polaritas) lalu ambil kalimat paling representatif.

    sent_df wajib punya kolom: sentence, review_idx, asp_<aspek> (kelas), conf_<aspek> (probabilitas kelas itu).
    """
    mask = sent_df[f"asp_{aspect}"].to_numpy() == polarity
    # head aspek dan head sentimen harus sepakat: kalimat pujian tidak boleh jadi bukti keluhan
    # (contoh salah sebelumnya: "100% worth the wait" masuk keluhan Harga & value)
    if "prob_pos" in sent_df.columns:
        p = sent_df["prob_pos"].to_numpy()
        mask &= (p < 0.4) if polarity == 2 else (p > 0.6)
    sel = np.where(mask)[0]
    if len(sel) == 0:
        return []
    x = emb[sel]
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
    k = int(min(max_clusters, max(1, len(sel) // 5)))
    labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(x) if k > 1 else np.zeros(len(sel), int)
    out = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        if len(idx) < min(min_size, len(sel)):
            continue
        centroid = x[idx].mean(0)
        # medoid berbobot keyakinan model: dekat ke pusat cluster dan diprediksi yakin
        conf = sent_df.iloc[sel[idx]][f"conf_{aspect}"].to_numpy()
        if "prob_pos" in sent_df.columns:  # tambah bobot keyakinan sentimen searah polaritas
            pp = sent_df.iloc[sel[idx]]["prob_pos"].to_numpy()
            conf = conf + (1 - pp if polarity == 2 else pp)
        best = idx[np.argmax(x[idx] @ centroid + 0.2 * conf)]
        rows = sent_df.iloc[sel[idx]]
        out.append({
            "quote": sent_df.iloc[sel[best]]["sentence"],
            "n_sentences": int(len(idx)),
            "n_reviews": int(rows["review_idx"].nunique()),
            "review_idx": int(sent_df.iloc[sel[best]]["review_idx"]),
        })
    return sorted(out, key=lambda d: -d["n_reviews"])


# ---------------- 3. teks alasan ----------------
def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def explanation_text(report: dict) -> str:
    """Susun penjelasan berbahasa Indonesia dari angka-angka hasil model (template, bukan generatif)."""
    o = report["overall"]
    lines = [
        f"Verdict: {o['verdict']}. Dari {o['n_reviews']} review yang dianalisis, "
        f"{pct(o['pred_rec_rate'])} (±{o['margin_pp']:.0f} poin persen) diprediksi merekomendasikan game ini."
    ]
    if report.get("personal"):
        p = report["personal"]
        lines.append(f"Dengan prioritasmu ({', '.join(p['priorities'])}), skor personal {pct(p['score'])} -> {p['verdict']}.")
    pros, cons = report["pros"], report["cons"]
    if pros:
        parts = [f"{ASPECT_NAMES_ID[a['aspect']]} ({pct(a['pos_share'])} dari {a['n_mentions']} review yang membahasnya positif)"
                 for a in pros[:3]]
        lines.append("Yang paling disukai: " + "; ".join(parts) + ".")
    if cons:
        parts = [f"{ASPECT_NAMES_ID[a['aspect']]} ({pct(a['neg_share'])} dari {a['n_mentions']} review yang membahasnya negatif)"
                 for a in cons[:3]]
        lines.append("Yang paling dikeluhkan: " + "; ".join(parts) + ".")
        top = cons[0]
        if top.get("evidence"):
            q = top["evidence"][0]
            lines.append(f"Keluhan yang paling sering muncul soal {ASPECT_NAMES_ID[top['aspect']].lower()}: "
                         f"\"{q['quote']}\" (mirip dengan {q['n_reviews']} review lain).")
    if not pros and not cons:
        lines.append("Tidak ada aspek yang cukup sering dibahas untuk disimpulkan.")
    if o["n_reviews"] < 30:
        lines.append("Catatan: jumlah review sedikit, jadi verdict ini kurang pasti.")
    elif o["margin_pp"] >= 10:
        lines.append("Catatan: rentang ketidakpastian lebar; review-review ini cukup ambigu bagi model.")
    if report.get("steam_label_rate") is not None:
        lines.append(f"Sebagai pembanding, label asli Steam pada review yang sama: {pct(report['steam_label_rate'])} merekomendasikan.")
    return "\n".join(lines)


# ==================== predict (sel 34 notebook) ====================
import json
import math
import time

import numpy as np
import pandas as pd
import torch

META_COLS = ["playtime_at_review_h", "playtime_forever_h", "author_num_reviews",
             "received_for_free", "written_during_early_access"]


def steam_df_to_model_input(df: pd.DataFrame) -> pd.DataFrame:
    """Samakan nama kolom hasil steam_api dengan yang dipakai saat training."""
    df = df.copy()
    if "author_playtime_at_review" in df.columns:
        df["playtime_at_review_h"] = pd.to_numeric(df["author_playtime_at_review"], errors="coerce") / 60
    if "author_playtime_forever" in df.columns:
        df["playtime_forever_h"] = pd.to_numeric(df["author_playtime_forever"], errors="coerce") / 60
    for c in ["received_for_free", "written_during_early_access"]:
        if c in df.columns:
            df[c] = df[c].astype(str).str.lower().isin(["true", "1"]).astype(int)
    if "voted_up" in df.columns and "label" not in df.columns:
        df["label"] = df["voted_up"].astype(str).str.lower().isin(["true", "1"]).astype(int)
    return df


class LayakBeliPredictor:
    def __init__(self, run_dir, device: str = "auto"):
        self.device = pick_device(device)
        self.model, self.encoder, self.cfg, self.scaler = load_model(run_dir, self.device)
        self.aspect_trained = bool(self.cfg.get("aspect_head_trained"))

    # ---------- satu review ----------
    def explain_review(self, text: str) -> dict:
        df = pd.DataFrame({"review": [clean_text(text)]})
        p = predict(self.model, self.encoder, df, self.device, self.scaler, mc_samples=20)
        meta = torch.zeros((1, len(META_FEATURES)), device=self.device) if self.scaler else None
        res = {
            "prob_recommended": float(p["prob_pos"][0]),
            "uncertainty_std": float(p["prob_pos_std"][0]),
            "highlights": token_importance(self.model, self.encoder, df["review"][0], self.device, meta),
            "aspects": {},
        }
        if self.aspect_trained:
            for j, a in enumerate(ASPECTS):
                probs = p["aspect_probs"][0, j]
                res["aspects"][a] = {"class": ["none", "pos", "neg"][int(probs.argmax())], "probs": probs.round(3).tolist()}
        else:
            for a, c in zip(ASPECTS, lexicon_aspects(df["review"][0], res["prob_recommended"] >= 0.5)):
                res["aspects"][a] = {"class": ["none", "pos", "neg"][c], "source": "lexicon"}
        return res

    # ---------- banyak review (satu game) ----------
    def analyze(self, reviews: pd.DataFrame, mc_samples: int = 20, weights: dict | None = None,
                max_sentences: int = 1500, evidence: bool = True, highlights: bool = True) -> tuple[dict, pd.DataFrame]:
        t0 = time.perf_counter()
        df = steam_df_to_model_input(reviews)
        df["review"] = df["review"].map(clean_text)
        df = df[(df["review"].str.len() > 0) & ~df["review"].map(is_ascii_art)].reset_index(drop=True)
        n = len(df)
        if n == 0:
            raise ValueError("Tidak ada review yang bisa dianalisis.")

        pred = predict(self.model, self.encoder, df, self.device, self.scaler, mc_samples=mc_samples)
        prob = pred["prob_pos"]
        hard = (prob >= 0.5).astype(int)
        rate = float(hard.mean())
        mc_std = float((pred["mc_pos_samples"] >= 0.5).mean(axis=1).std()) if mc_samples else 0.0
        sampling_se = math.sqrt(max(rate * (1 - rate), 1e-9) / n)
        margin_pp = 1.96 * math.sqrt(mc_std ** 2 + sampling_se ** 2) * 100

        # ----- kalimat (untuk aspek fallback + bukti) -----
        sents = [(i, s) for i, t in enumerate(df["review"]) for s in split_sentences(t)][:max_sentences]
        sent_df = pd.DataFrame(sents, columns=["review_idx", "sentence"])
        emb = np.zeros((0, 1))
        if len(sent_df):
            sin = sent_df.rename(columns={"sentence": "review"})
            for c in META_COLS:
                if c in df.columns:
                    sin[c] = df[c].to_numpy()[sent_df["review_idx"].to_numpy()]
            sp = predict(self.model, self.encoder, sin, self.device, self.scaler, return_embeddings=True)
            emb = sp["embeddings"]
            sent_df["prob_pos"] = sp["prob_pos"]
            for j, a in enumerate(ASPECTS):
                if self.aspect_trained:
                    sent_df[f"asp_{a}"] = sp["aspect_probs"][:, j].argmax(-1)
                    sent_df[f"conf_{a}"] = sp["aspect_probs"][:, j].max(-1)
                else:
                    mention = np.array([lexicon_aspects(s)[j] > 0 for s in sent_df["sentence"]])
                    sent_df[f"asp_{a}"] = np.where(mention, np.where(sent_df["prob_pos"] >= 0.5, 1, 2), 0)
                    sent_df[f"conf_{a}"] = np.abs(sent_df["prob_pos"] - 0.5) * 2

        # ----- aspek per review -----
        if self.aspect_trained:
            asp_cls = pred["aspect_probs"].argmax(-1)
        else:
            asp_cls = np.zeros((n, len(ASPECTS)), dtype=int)
            for j, a in enumerate(ASPECTS):
                if len(sent_df):
                    g = sent_df.groupby("review_idx")[f"asp_{a}"]
                    has_neg, has_pos = g.apply(lambda s: (s == 2).any()), g.apply(lambda s: (s == 1).any())
                    for ridx in g.groups:
                        asp_cls[ridx, j] = 2 if has_neg[ridx] else (1 if has_pos[ridx] else 0)

        min_mentions = max(3, math.ceil(0.03 * n))
        aspects = []
        for j, a in enumerate(ASPECTS):
            pos, neg = int((asp_cls[:, j] == 1).sum()), int((asp_cls[:, j] == 2).sum())
            m = pos + neg
            aspects.append({
                "aspect": a, "name": ASPECT_NAMES_ID[a], "n_mentions": m, "mention_rate": m / n,
                "n_pos": pos, "n_neg": neg,
                "pos_share": pos / m if m else None, "neg_share": neg / m if m else None,
                "enough_data": m >= min_mentions,
            })
        pros = sorted([dict(a) for a in aspects if a["enough_data"] and a["pos_share"] >= 0.6], key=lambda a: -a["n_pos"])
        cons = sorted([dict(a) for a in aspects if a["enough_data"] and a["neg_share"] >= 0.4], key=lambda a: -a["n_neg"])

        meta0 = torch.zeros((1, len(META_FEATURES)), device=self.device) if self.scaler else None
        if evidence and len(sent_df):
            for group, pol in [(pros, 1), (cons, 2)]:
                for item in group[:3]:
                    item["evidence"] = cluster_evidence(sent_df, emb, item["aspect"], pol)
                    if highlights and item["evidence"]:
                        q = item["evidence"][0]
                        q["highlights"] = token_importance(
                            self.model, self.encoder, q["quote"], self.device, meta0,
                            aspect=item["aspect"] if self.aspect_trained else None, polarity=pol)

        report = {
            "overall": {
                "n_reviews": n, "pred_rec_rate": rate, "mean_prob": float(prob.mean()),
                "margin_pp": margin_pp, "mc_std_pp": mc_std * 100, "verdict": verdict_from_rate(rate, n),
            },
            "aspects": aspects, "pros": pros, "cons": cons,
            "aspect_source": "model" if self.aspect_trained else "lexicon+sentimen model",
            "steam_label_rate": float(df["label"].mean()) if "label" in df.columns else None,
        }

        if weights and any(v > 0 for v in weights.values()):
            usable = [a for a in aspects if weights.get(a["aspect"], 0) > 0 and a["enough_data"]]
            if usable:
                w = np.array([weights[a["aspect"]] for a in usable], dtype=float)
                asp_score = float((w * np.array([a["pos_share"] for a in usable])).sum() / w.sum())
                score = 0.5 * rate + 0.5 * asp_score
                report["personal"] = {
                    "score": score, "verdict": verdict_from_rate(score, n),
                    "priorities": [ASPECT_NAMES_ID[a["aspect"]] for a in sorted(usable, key=lambda a: -weights[a["aspect"]])],
                }
        report["explanation"] = explanation_text(report)
        report["runtime_s"] = round(time.perf_counter() - t0, 2)

        per_review = df.copy()
        per_review["prob_recommended"] = prob
        per_review["uncertainty_std"] = pred["prob_pos_std"]
        per_review["pred_label"] = hard
        for j, a in enumerate(ASPECTS):
            per_review[f"aspek_{a}"] = pd.Series(asp_cls[:, j]).map({0: "", 1: "pos", 2: "neg"}).to_numpy()
        return report, per_review


# ==================== versi web: inferensi lebih cepat di CPU ====================
@torch.no_grad()
def predict(model, encoder, df: pd.DataFrame, device, meta_scaler=None, batch_size=64,
            mc_samples: int = 0, return_embeddings: bool = False) -> dict:
    """Pengganti predict() notebook untuk server CPU.

    - Review diurutkan per panjang supaya padding per batch minimal.
    - Encoder DistilBERT dijalankan SEKALI; MC Dropout hanya diulang di head (last-layer MC Dropout),
      jadi 20 sampel ketidakpastian hampir tidak menambah waktu.
    """
    device = torch.device(device)
    ds = ReviewDataset(df, encoder, meta_scaler)
    n = len(ds)
    order = np.argsort([len(x) for x in ds.ids], kind="stable")
    collate = make_collate(encoder.pad_id)
    use_meta = meta_scaler is not None
    model.eval()
    pooled_all, meta_all = [None] * n, [None] * n
    for s in range(0, n, batch_size):
        idx = order[s:s + batch_size]
        batch = collate([ds[int(k)] for k in idx])
        batch = {k: v.to(device) for k, v in batch.items()}
        pooled = model.encode(batch["input_ids"], batch["attention_mask"]).float()
        for j, k in enumerate(idx):
            pooled_all[int(k)] = pooled[j]
            meta_all[int(k)] = batch["meta"][j]
    pooled = torch.stack(pooled_all) if n else torch.zeros((0, model.head.sentiment.in_features))
    meta = torch.stack(meta_all) if (n and use_meta) else None

    def head_pass(dropout_on: bool):
        model.head.dropout.train(dropout_on)
        sent, asp = model.head(pooled, meta)
        model.head.dropout.train(False)
        return torch.softmax(sent.float(), -1)[:, 1].cpu().numpy(), torch.softmax(asp.float(), -1).cpu().numpy()

    pos, asp = head_pass(False)
    out = {"prob_pos": pos, "aspect_probs": asp, "prob_pos_std": np.zeros(n), "mc_pos_samples": None}
    if mc_samples > 0:
        samples = np.stack([head_pass(True)[0] for _ in range(mc_samples)])
        out["prob_pos_std"] = samples.std(0)
        out["mc_pos_samples"] = samples
    if return_embeddings:
        out["embeddings"] = pooled.cpu().numpy()
    return out
