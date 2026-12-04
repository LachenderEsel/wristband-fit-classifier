"""Schnelltest: Welche Merkmals-Transformation macht die Positions-Erkennung
session-invariant? Train auf P1_1, Test auf P1_2 (gemeinsame Positionen)."""
from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

from dataio import SENSOR_COLS, load_person, positions_only


def row_zscore(X: np.ndarray) -> np.ndarray:
    """z-Score QUER ueber die 16 Sensoren pro Zeile (entfernt globalen Offset+Skala)."""
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-9
    return (X - mu) / sd


def session_standardize(X: np.ndarray) -> np.ndarray:
    """pro Sensor ueber die GANZE Session zentrieren+skalieren (Session als Kalibrierung)."""
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True) + 1e-9
    return (X - mu) / sd


def rank_transform(X: np.ndarray) -> np.ndarray:
    """Rang der 16 Sensoren pro Zeile (nur die Reihenfolge zaehlt)."""
    return np.argsort(np.argsort(X, axis=1), axis=1).astype(float)


def main() -> None:
    s1 = positions_only(load_person(1, 1))
    s2 = positions_only(load_person(1, 2))
    common = sorted(set(s1["label"]) & set(s2["label"]))
    s1 = s1[s1["label"].isin(common)]
    s2 = s2[s2["label"].isin(common)]

    X1, y1 = s1[SENSOR_COLS].values.astype(float), s1["label"].values
    X2, y2 = s2[SENSOR_COLS].values.astype(float), s2["label"].values

    transforms = {
        "roh (Referenz)": lambda X: X,
        "row-zscore (pro Sample)": row_zscore,
        "session-standardize": session_standardize,
        "rang pro Sample": rank_transform,
    }

    print(f"Train P1_1 -> Test P1_2 | {len(common)} Positionen | Zufall ~ {1/len(common):.3f}\n")
    print(f"{'Transformation':28s} {'Accuracy':>9s}")
    print("-" * 40)
    for name, fn in transforms.items():
        clf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
        clf.fit(fn(X1), y1)
        acc = accuracy_score(y2, clf.predict(fn(X2)))
        print(f"{name:28s} {acc:9.3f}")


if __name__ == "__main__":
    main()
