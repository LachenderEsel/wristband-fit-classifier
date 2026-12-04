"""Explorative Datenanalyse fuer Person 1 (P1_1 + P1_2).

Fragen, die wir beantworten wollen:
  1. Wie sind die Daten verteilt (Positionen, Samples, Sensor-Wertebereiche)?
  2. Sind die Positionen innerhalb EINER Session ueberhaupt trennbar?
  3. Wie stark driftet das Signal zwischen Session 1 und Session 2?
  4. Wie gut klassifiziert eine einfache Baseline (a) innerhalb Session, (b) ueber Sessions?

Ergebnisse -> stdout, Grafiken -> reports/figures/.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataio import SENSOR_COLS, load_person, positions_only, split_label

FIG_DIR = Path(__file__).resolve().parents[1] / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def grid_distance(y_true: list[str], y_pred: list[str]) -> np.ndarray:
    """Manhattan-Abstand im Raster zwischen wahrer und vorhergesagter Position."""
    d = []
    for t, p in zip(y_true, y_pred):
        tr, tc = split_label(t)
        pr, pc = split_label(p)
        d.append(abs(tr - pr) + abs(tc - pc))
    return np.array(d)


def main() -> None:
    s1 = load_person(1, 1)
    s2 = load_person(1, 2)

    # --- 1. Grundlegende Struktur ---------------------------------------
    section("1. Grundstruktur")
    for name, df in [("P1_1", s1), ("P1_2", s2)]:
        pos = positions_only(df)
        dur = (df["ts"].iloc[-1] - df["ts"].iloc[0]) / 1000.0
        print(
            f"{name}: {len(df):5d} Zeilen, {df['label'].nunique()-1:2d} Positionen, "
            f"je {int(pos.groupby('label').size().mean())} Samples, Dauer {dur:.0f}s"
        )

    lab1 = set(positions_only(s1)["label"])
    lab2 = set(positions_only(s2)["label"])
    print(f"\nNur in P1_1: {sorted(lab1 - lab2)}")
    print(f"Nur in P1_2: {sorted(lab2 - lab1)}")
    print(f"Gemeinsam  : {len(lab1 & lab2)} Positionen")

    # --- 2. Sensor-Wertebereiche ----------------------------------------
    section("2. Sensor-Wertebereiche (P1_1, gelabelte Samples)")
    p1 = positions_only(s1)
    desc = p1[SENSOR_COLS].agg(["min", "max", "mean", "std"]).T
    desc["range"] = desc["max"] - desc["min"]
    print(desc.round(0).to_string())

    # --- 3. Signalstabilitaet innerhalb einer Position ------------------
    section("3. Signalstabilitaet: Std INNERHALB Position vs. ZWISCHEN Positionen")
    within = p1.groupby("label")[SENSOR_COLS].std().mean().mean()
    between = p1.groupby("label")[SENSOR_COLS].mean().std().mean()
    print(f"mittlere Std innerhalb einer Position : {within:.1f}")
    print(f"mittlere Std zwischen Positionen      : {between:.1f}")
    print(f"Verhaeltnis (between/within)          : {between/within:.2f}  (>1 = trennbar)")

    # --- 4. Cross-Session-Drift auf gemeinsamen Positionen --------------
    section("4. Drift zwischen Session 1 und 2 (gemeinsame Positionen)")
    common = sorted(lab1 & lab2)
    m1 = positions_only(s1).groupby("label")[SENSOR_COLS].mean().loc[common]
    m2 = positions_only(s2).groupby("label")[SENSOR_COLS].mean().loc[common]
    drift = (m1 - m2).abs().mean(axis=1)
    print("mittlere |Differenz| der Sensormittel pro Position (S1 vs S2):")
    print(f"  min {drift.min():.0f} | median {drift.median():.0f} | max {drift.max():.0f}")
    print(f"  (zum Vergleich: Trennung zwischen Positionen ~{between:.0f})")

    # --- 5. Baseline-Klassifikation -------------------------------------
    section("5. Baseline: RandomForest auf 16 Rohsensoren")

    # (a) innerhalb Session 1: stratifizierter 70/30-Split
    Xa = p1[SENSOR_COLS].values
    ya = p1["label"].values
    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=0)
    tr, te = next(sss.split(Xa, ya))
    clf = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1))
    clf.fit(Xa[tr], ya[tr])
    acc_in = accuracy_score(ya[te], clf.predict(Xa[te]))
    print(f"(a) innerhalb Session 1 (70/30 split) : Accuracy = {acc_in:.3f}")

    # (b) ueber Sessions: trainiere S1, teste S2, nur gemeinsame Positionen
    tr1 = positions_only(s1)
    te2 = positions_only(s2)
    tr1 = tr1[tr1["label"].isin(common)]
    te2 = te2[te2["label"].isin(common)]
    clf2 = make_pipeline(StandardScaler(), RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1))
    clf2.fit(tr1[SENSOR_COLS].values, tr1["label"].values)
    pred2 = clf2.predict(te2[SENSOR_COLS].values)
    acc_cross = accuracy_score(te2["label"].values, pred2)
    gd = grid_distance(list(te2["label"].values), list(pred2))
    print(f"(b) train S1 -> test S2 (gemeinsam)   : Accuracy = {acc_cross:.3f}")
    print(f"    Raster-Abstand der Fehler: median {np.median(gd):.0f}, mean {gd.mean():.2f}")
    print(f"    (Zufallsniveau ~ {1/len(common):.3f})")

    # --- Grafiken -------------------------------------------------------
    # Heatmap: mittlere Sensorantwort pro Position (Session 1)
    mean_s1 = positions_only(s1).groupby("label")[SENSOR_COLS].mean()
    znorm = (mean_s1 - mean_s1.mean()) / mean_s1.std()
    fig, ax = plt.subplots(figsize=(8, 10))
    im = ax.imshow(znorm.values, aspect="auto", cmap="viridis")
    ax.set_xticks(range(16)); ax.set_xticklabels(SENSOR_COLS, rotation=90)
    ax.set_yticks(range(len(znorm))); ax.set_yticklabels(znorm.index, fontsize=7)
    ax.set_title("P1_1: z-norm. mittlere Sensorantwort pro Position")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(FIG_DIR / "p1_heatmap_positions.png", dpi=120); plt.close(fig)

    # PCA 2D: beide Sessions, zeigt Drift
    both = pd.concat([
        positions_only(s1).assign(sess="S1"),
        positions_only(s2).assign(sess="S2"),
    ], ignore_index=True)
    Xp = StandardScaler().fit_transform(both[SENSOR_COLS].values)
    pcs = PCA(n_components=2, random_state=0).fit_transform(Xp)
    fig, ax = plt.subplots(figsize=(8, 7))
    for sess, marker in [("S1", "o"), ("S2", "^")]:
        m = both["sess"].values == sess
        ax.scatter(pcs[m, 0], pcs[m, 1], s=3, alpha=0.3, marker=marker, label=sess)
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    ax.set_title("PCA der Sensordaten P1 – Session 1 (o) vs Session 2 (^)")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIG_DIR / "p1_pca_sessions.png", dpi=120); plt.close(fig)

    print(f"\nGrafiken gespeichert unter {FIG_DIR}")


if __name__ == "__main__":
    main()
