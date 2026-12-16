"""
ELM401 - Sentetik I/Q veri üretici (v0)
Rapor Tablo 4.1 parametreleri temel alınmıştır.

Etiket vektörü (C = 4):  [AWGN, NBI, DARBELI, CHIRP]
Temiz pencere = [0, 0, 0, 0]

Kullanım:
    python uretici.py --adet 2000 --cikis veri_v0 --tohum 2026
"""
import argparse, json, os, time
import numpy as np

# ------------------------------------------------------------------ ayarlar
AYAR = dict(
    fs=2.048e6,          # örnekleme hızı (RTL-SDR ile aynı)
    N=1024,              # pencere uzunluğu (karmaşık örnek)
    sps=8,               # örnek / sembol  -> sembol hızı 256 kBd
    beta=0.35,           # yükseltilmiş kosinüs yuvarlanma katsayısı
    # AWGN etiketi: 1 ise düşük SNR, 0 ise yüksek "taban" SNR (gürültü HER ZAMAN var)
    snr_awgn=(-10.0, 10.0),
    snr_taban=(25.0, 35.0),
    # NBI
    nbi_ton=(1, 3),
    nbi_frekans_orani=0.9,    # |f| <= 0.9 * fs/2  (rapor)
    nbi_sir=(-10.0, 10.0),
    # Darbeli (Bernoulli-Gauss, kısa patlamalar)
    darbe_p=(0.001, 0.05),
    darbe_isr=(0.0, 20.0),    # darbe gücü / sinyal gücü (dB) -- rapordaki tanımdan farklı, bkz. not
    darbe_uzunluk=(1, 4),     # patlama uzunluğu (örnek)
    # Chirp
    chirp_f0=0.8e6,           # |f0| <= 0.8 MHz
    chirp_bant=(0.2e6, 1.6e6),
    chirp_sir=(-10.0, 10.0),
    # Donanım bozulmaları
    frekans_kaymasi=2e3,      # ±2 kHz
    iq_kazanc_db=0.5,         # ±0.5 dB
    # Etiket kombinasyonu dağılımı: kaç bozucu aynı anda
    k_olasilik={0: 0.20, 1: 0.40, 2: 0.30, 3: 0.10},
    # Ayrım oranları
    oran=(0.70, 0.15, 0.15),
)
ETIKETLER = ["AWGN", "NBI", "DARBELI", "CHIRP"]


# ------------------------------------------------------------------ yardımcılar
def db2lin(x):
    return 10.0 ** (x / 10.0)


def guc(x):
    return float(np.mean(np.abs(x) ** 2))


def rc_filtre(beta, sps, span=8):
    """Yükseltilmiş kosinüs darbe şekillendirici (birim enerji)."""
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.sinc(t) * np.cos(np.pi * beta * t)
    payda = 1 - (2 * beta * t) ** 2
    tekil = np.isclose(payda, 0)
    h[~tekil] /= payda[~tekil]
    h[tekil] = np.pi / 4 * np.sinc(1 / (2 * beta))
    return h / np.sqrt(np.sum(h ** 2))


def faydali_sinyal(rng, a):
    """QPSK veya BPSK, darbe şekillendirilmiş, birim güç."""
    N, sps = a["N"], a["sps"]
    h = rc_filtre(a["beta"], sps)
    n_sem = N // sps + 3 * (len(h) // sps) + 4
    mod = rng.choice(["QPSK", "BPSK"])
    if mod == "QPSK":
        sem = (rng.choice([-1, 1], n_sem) + 1j * rng.choice([-1, 1], n_sem)) / np.sqrt(2)
    else:
        sem = rng.choice([-1, 1], n_sem).astype(complex)
    yuk = np.zeros(n_sem * sps, complex)
    yuk[::sps] = sem
    s = np.convolve(yuk, h, mode="same")
    bas = rng.integers(len(h), len(s) - N - len(h))   # geçici bölgeleri atla
    s = s[bas:bas + N]
    return s / np.sqrt(guc(s)), mod


def nbi(rng, a, Ps):
    N, fs = a["N"], a["fs"]
    n = np.arange(N)
    M = int(rng.integers(a["nbi_ton"][0], a["nbi_ton"][1] + 1))
    sir = rng.uniform(*a["nbi_sir"])
    fmax = a["nbi_frekans_orani"] * fs / 2
    f = rng.uniform(-fmax, fmax, M)
    A = rng.uniform(0.5, 1.0, M)
    phi = rng.uniform(0, 2 * np.pi, M)
    i = np.sum(A[:, None] * np.exp(1j * (2 * np.pi * f[:, None] * n / fs + phi[:, None])), axis=0)
    i *= np.sqrt(Ps / db2lin(sir) / guc(i))
    return i, dict(nbi_ton=M, nbi_f_hz=f.round(1).tolist(), nbi_sir_db=round(sir, 2))


def darbeli(rng, a, Ps):
    N = a["N"]
    p = rng.uniform(*a["darbe_p"])
    isr = rng.uniform(*a["darbe_isr"])
    b = rng.random(N) < p
    if not b.any():                      # etiket=1 ise en az bir darbe ZORUNLU
        b[rng.integers(0, N)] = True
    # her başlangıçtan kısa patlama
    Lmax = a["darbe_uzunluk"][1]
    maske = np.zeros(N, bool)
    for k in np.flatnonzero(b):
        L = int(rng.integers(a["darbe_uzunluk"][0], Lmax + 1))
        maske[k:k + L] = True
    sig2 = Ps * db2lin(isr)
    g = np.sqrt(sig2 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    return g * maske, dict(darbe_p=round(p, 4), darbe_isr_db=round(isr, 2),
                           darbe_ornek=int(maske.sum()))


def chirp(rng, a, Ps):
    N, fs = a["N"], a["fs"]
    t = np.arange(N) / fs
    T = N / fs
    B = rng.uniform(*a["chirp_bant"])
    yon = rng.choice([-1, 1])
    # f0 ve f0 + yon*B ikisi de ±0.95*fs/2 içinde kalsın
    sinir = 0.95 * fs / 2
    lo, hi = -min(a["chirp_f0"], sinir), min(a["chirp_f0"], sinir)
    if yon > 0:
        hi = min(hi, sinir - B)
    else:
        lo = max(lo, -sinir + B)
    if lo > hi:                          # bant çok geniş: ortala
        lo = hi = -yon * B / 2
    f0 = rng.uniform(lo, hi)
    mu = yon * B / T                     # pencere boyunca B kadar tarama
    sir = rng.uniform(*a["chirp_sir"])
    i = np.exp(1j * (2 * np.pi * (f0 * t + 0.5 * mu * t ** 2) + rng.uniform(0, 2 * np.pi)))
    i *= np.sqrt(Ps / db2lin(sir))
    return i, dict(chirp_f0_hz=round(f0, 1), chirp_bant_hz=round(yon * B, 1),
                   chirp_sir_db=round(sir, 2))


def donanim_bozulmasi(rng, a, x):
    n = np.arange(len(x))
    df = rng.uniform(-a["frekans_kaymasi"], a["frekans_kaymasi"])
    g = db2lin(rng.uniform(-a["iq_kazanc_db"], a["iq_kazanc_db"]) / 2)  # genlik oranı
    x = x * np.exp(1j * (2 * np.pi * df * n / a["fs"] + rng.uniform(0, 2 * np.pi)))
    x = x.real * g + 1j * x.imag / g
    return x, dict(df_hz=round(df, 1), iq_kazanc_lin=round(float(g), 4))


def etiket_sec(rng, a):
    k = rng.choice(list(a["k_olasilik"]), p=list(a["k_olasilik"].values()))
    y = np.zeros(4, np.uint8)
    y[rng.choice(4, size=k, replace=False)] = 1
    return y


def tek_pencere(idx, a, ana_tohum):
    rng = np.random.default_rng([ana_tohum, idx])     # her pencere kendi tohumu
    y = etiket_sec(rng, a)
    s, mod = faydali_sinyal(rng, a)
    Ps = 1.0
    x = s.copy()
    meta = dict(idx=idx, mod=mod)
    if y[1]:
        i, m = nbi(rng, a, Ps); x += i; meta.update(m)
    if y[2]:
        i, m = darbeli(rng, a, Ps); x += i; meta.update(m)
    if y[3]:
        i, m = chirp(rng, a, Ps); x += i; meta.update(m)
    snr = rng.uniform(*(a["snr_awgn"] if y[0] else a["snr_taban"]))
    w = np.sqrt(Ps / db2lin(snr) / 2) * (rng.standard_normal(a["N"]) + 1j * rng.standard_normal(a["N"]))
    x += w
    meta["snr_db"] = round(snr, 2)
    x, m = donanim_bozulmasi(rng, a, x); meta.update(m)
    x = x / np.sqrt(guc(x))                           # pencere başına RMS normalizasyonu
    meta["etiket"] = y.tolist()
    return x.astype(np.complex64), y, meta


def spektrogram(x, L=64, R=16, eps=1e-10):
    """Rapor Denk. (2.7)-(2.8): Hann, L=64, R=16 -> 64 x 61, dB, fftshift'li."""
    w = np.hanning(L).astype(np.float32)
    M = (len(x) - L) // R + 1
    cer = np.stack([x[m * R:m * R + L] * w for m in range(M)], axis=1)   # L x M
    X = np.fft.fftshift(np.fft.fft(cer, axis=0), axes=0)
    return 10 * np.log10(np.abs(X) ** 2 + eps).astype(np.float32)


def ayir(n, oran, tohum):
    """Pencereler birbirinden bağımsız üretildiği için idx bazlı ayırma sızıntısızdır."""
    p = np.random.default_rng(tohum).permutation(n)
    a, b = int(oran[0] * n), int((oran[0] + oran[1]) * n)
    return {"egitim": np.sort(p[:a]), "dogrulama": np.sort(p[a:b]), "test": np.sort(p[b:])}


# ------------------------------------------------------------------ ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adet", type=int, default=2000)
    ap.add_argument("--cikis", default="veri_v0")
    ap.add_argument("--tohum", type=int, default=2026)
    arg = ap.parse_args()
    os.makedirs(arg.cikis, exist_ok=True)

    t0 = time.time()
    X = np.empty((arg.adet, AYAR["N"]), np.complex64)
    Y = np.empty((arg.adet, 4), np.uint8)
    with open(os.path.join(arg.cikis, "meta.jsonl"), "w", encoding="utf-8") as f:
        for i in range(arg.adet):
            X[i], Y[i], m = tek_pencere(i, AYAR, arg.tohum)
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
    np.save(os.path.join(arg.cikis, "iq.npy"), X)
    np.save(os.path.join(arg.cikis, "etiket.npy"), Y)
    np.savez(os.path.join(arg.cikis, "ayrim.npz"), **ayir(arg.adet, AYAR["oran"], arg.tohum))
    with open(os.path.join(arg.cikis, "ayar.json"), "w", encoding="utf-8") as f:
        json.dump(dict(AYAR, k_olasilik={str(k): v for k, v in AYAR["k_olasilik"].items()},
                       tohum=arg.tohum, adet=arg.adet, etiketler=ETIKETLER), f, indent=2, ensure_ascii=False)

    sure = time.time() - t0
    print(f"{arg.adet} pencere, {sure:.1f} s  ({arg.adet / sure:.0f} pencere/s)")
    print("Etiket oranları:", dict(zip(ETIKETLER, Y.mean(0).round(3))))
    print("Temiz pencere oranı:", round(float((Y.sum(1) == 0).mean()), 3))
    print("Bozucu sayısı dağılımı:", np.bincount(Y.sum(1), minlength=4))


if __name__ == "__main__":
    main()
