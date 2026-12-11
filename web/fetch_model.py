"""Build step Vercel: taruh model di ./model supaya ikut masuk bundle function."""
from pathlib import Path

from model_fetch import download_model

if __name__ == "__main__":
    download_model(Path(__file__).resolve().parent / "model")
