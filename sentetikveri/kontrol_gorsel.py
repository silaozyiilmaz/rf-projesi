"""Üretilen veriden her etiket türü için örnek spektrogram çizer ve tekrar üretilebilirliği sınar."""
import sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from uretici import spektrogram, tek_pencere, AYAR, ETIKETLER

klasor = sys.argv[1] if len(sys.argv) > 1 else "veri_v0"
X = np.load(f"{klasor}/iq.npy"); Y = np.load(f"{klasor}/etiket.npy")
ayar = json.load(open(f"{klasor}/ayar.json", encoding="utf-8"))

# 1) Tekrar üretilebilirlik: aynı tohum + idx -> aynı pencere
x2, _, _ = tek_pencere(17, AYAR, ayar["tohum"])
print("Tekrar üretilebilirlik (idx=17):", np.array_equal(x2, X[17]))

# 2) Örnek spektrogramlar
hedefler = [("Temiz", [0, 0, 0, 0]), ("AWGN", [1, 0, 0, 0]), ("NBI", [0, 1, 0, 0]),
            ("Darbeli", [0, 0, 1, 0]), ("Chirp", [0, 0, 0, 1]), ("NBI + Chirp", [0, 1, 0, 1])]
fs = AYAR["fs"]
fig, ax = plt.subplots(2, 3, figsize=(13, 7))
for a, (ad, y) in zip(ax.ravel(), hedefler):
    i = int(np.flatnonzero((Y == y).all(1))[0])
    S = spektrogram(X[i])
    print(f"{ad}: spektrogram boyutu {S.shape}")
    a.imshow(S, aspect="auto", origin="lower", cmap="viridis",
             extent=[0, AYAR["N"] / fs * 1e3, -fs / 2e6, fs / 2e6])
    a.set_title(f"{ad} (idx={i})"); a.set_xlabel("Zaman (ms)"); a.set_ylabel("Frekans (MHz)")
fig.suptitle("Sentetik veri v0 – örnek spektrogramlar (Hann, L=64, R=16)")
fig.tight_layout(); fig.savefig(f"{klasor}/ornek_spektrogramlar.png", dpi=120)
print("Kaydedildi:", f"{klasor}/ornek_spektrogramlar.png")
