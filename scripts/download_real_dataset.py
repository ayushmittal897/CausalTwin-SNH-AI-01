"""Download and verify the real UCI Appliances Energy Prediction dataset."""

from __future__ import annotations

import hashlib
from pathlib import Path
import pandas as pd
import requests

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00374/energydata_complete.csv"
ROOT = Path(__file__).resolve().parent.parent
RAW_PATH = ROOT / "data" / "raw" / "energydata_complete.csv"
PROCESSED_PATH = ROOT / "data" / "processed" / "uci_energy_window.csv"


def main() -> None:
    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROCESSED_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not RAW_PATH.exists():
        print(f"Downloading {URL} ...")
        resp = requests.get(URL, timeout=60)
        resp.raise_for_status()
        RAW_PATH.write_bytes(resp.content)
        print(f"Saved {len(resp.content):,} bytes to {RAW_PATH}")
    else:
        print(f"Using cached {RAW_PATH}")

    sha256 = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    df = pd.read_csv(RAW_PATH)
    print(f"Raw shape: {df.shape}, SHA256: {sha256[:16]}...")

    # Select interpretable operational & environmental columns and a rich dynamic 480-step (80-hour) window
    cols = ["date", "T_out", "RH_out", "Windspeed", "Press_mm_hg", "T1", "RH_1", "lights", "Appliances"]
    sub = df[cols].iloc[200:1160].copy().reset_index(drop=True)
    sub.to_csv(PROCESSED_PATH, index=False)
    print(f"Saved processed window {sub.shape} to {PROCESSED_PATH}")
    print(sub.describe().round(2))


if __name__ == "__main__":
    main()
