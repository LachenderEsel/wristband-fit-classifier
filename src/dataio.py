"""Laden und Aufbereiten der Armband-Sensordaten.

Jede Rohdatei (data/raw/P<person>_<session>.csv) hat 19 Spalten ohne Header:
  - Spalte  1..16: Lichtsensoren s1..s16
  - Spalte 17: Zeitstempel (ms, startet bei 0)
  - Spalte 18: Sample-Zaehler
  - Spalte 19: Label = Rasterposition (A1..F6) oder 'X' (Ruhe/Uebergang)
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SENSOR_COLS = [f"s{i}" for i in range(1, 17)]
COLUMNS = SENSOR_COLS + ["ts", "counter", "label"]

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def load_file(path: str | Path) -> pd.DataFrame:
    """Eine Rohdatei laden und benannte Spalten vergeben."""
    df = pd.read_csv(path, header=None, names=COLUMNS)
    df["label"] = df["label"].astype(str).str.strip()
    return df


def load_person(person: int, session: int) -> pd.DataFrame:
    """Eine Session einer Person laden, z.B. load_person(1, 1) -> P1_1.csv."""
    return load_file(RAW_DIR / f"P{person}_{session}.csv")


def split_label(label: str) -> tuple[int, int]:
    """Label 'B3' -> (Zeile=1, Spalte=3). Zeile A..F -> 0..5."""
    row = ord(label[0].upper()) - ord("A")
    col = int(label[1:])
    return row, col


def positions_only(df: pd.DataFrame) -> pd.DataFrame:
    """Nur die gelabelten Rasterpositionen behalten (ohne 'X')."""
    return df[df["label"] != "X"].copy()
