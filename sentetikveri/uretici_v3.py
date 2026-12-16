"""
ELM401 - Sentetik I/Q veri üretici  v3
=====================================
v3'te değişen (antenli3 gerçek kayıt testinden öğrenilen):
  * AWGN etiketi artık BANT İÇİ SNR'a göre: gürültü yalnızca faydalı sinyalin bandında ölçülür.
      AWGN = 1 : bant içi SNR  -5 ... +5 dB   (sinyal gürültüye gömülmüş)
      AWGN = 0 : bant içi SNR +15 ... +35 dB  (sinyal net)
      +5 ... +15 dB arası "gri bölge": eğitime konmaz.
    Ölçüm bandı en az 64 kHz alınır (spektrogramın 2 frekans hücresi; çok dar FM için).
  * Etiketlenen NBI ve chirp en az gürültünün +5 dB üstünde (64 kHz'lik hücrede) olur:
    gürültüye gömülüp görünmeyen bir bozucu "var" diye etiketlenmez.
  * Gürültü yine bütün 2 MHz'e yayılır (gerçekte olduğu gibi); sadece seviyesi bant içine göre ayarlanır.

v2'nin v0'a göre farkları (gerçek RTL-SDR kayıtlarından öğrenilenler):
  1. ETİKET TANIMI: Bir bozucu ancak FAYDALI SİNYALİN BANDINA düşüyorsa etiketlenir.
     Bandın dışındaki şeyler "arka plan"dır ve etiket almaz.
  2. ARKA PLAN (etiketsiz): komşu FM istasyonları (kıvrımlı) + cihazın kendi ince tonları.
  3. FAYDALI SİNYAL çeşitlendi: QPSK / BPSK (farklı hızlar) ve FM (sakin ya da hareketli).
  4. ALICI ETKİLERİ: bant kenarında düşüş, küçük DC noktası, I/Q kazanç+faz dengesizliği,
     8 bitlik kaba ölçüm (RTL-SDR'ın ADC'si).
  5. DARBE gücü sinyal+gürültüye göre (gürültünün içinde kaybolmasın).
  6. CHIRP faydalı bandın içinden mutlaka geçer.
  7. %5 oranında dördü birden.

Etiket vektörü (C = 4):  [AWGN, NBI, DARBELI, CHIRP]      Temiz = [0, 0, 0, 0]

Kullanım:
    py uretici_v3.py --adet 2000 --cikis veri_v3_deneme      (deneme)
    py uretici_v3.py --adet 100000 --cikis veri_v3           (asıl veri)
    py uretici_v3.py --ornek veri_v3_deneme                  (örnek resim çiz)
"""
import argparse, json, os, time
from functools import lru_cache
import numpy as np

AYAR = dict(
    fs=2.048e6, N=1024,
    # ---- faydalı sinyal
    mod_olasilik={"QPSK": 0.4, "BPSK": 0.2, "FM": 0.4},
    sps_secenek=[6, 8, 10, 12, 16],          # sayısal sinyalde örnek/sembol -> bant 230-460 kHz
    beta=0.35,
    fm_sapma=(0e3, 75e3),                    # FM frekans sapması (0'a yakın = "sakin" yayın)
    fm_ses=(1e3, 15e3),                      # FM'i oynatan "ses" tonlarının frekansı
    merkez_kayma=20e3,                       # faydalı sinyal tam ortada olmayabilir (±20 kHz)
    # ---- etiketli bozucular
    snr_awgn=(-5.0, 5.0), snr_taban=(15.0, 35.0),   # BANT İÇİ SNR (dB)
    olcum_bandi_min=64e3,
    bozucu_gurultu_ustu_db=5.0,              # NBI/chirp en az bu kadar gürültü üstünde
    nbi_ton=(1, 3), nbi_sir=(-10.0, 10.0),   # NBI tonları faydalı bandın İÇİNDE
    darbe_p=(0.001, 0.05), darbe_uzunluk=(1, 4),
    darbe_guc=(3.0, 20.0),                   # dB, (sinyal+gürültü) gücüne göre
    chirp_bant=(0.2e6, 1.6e6), chirp_sir=(-10.0, 10.0),
    k_olasilik={0: 0.20, 1: 0.35, 2: 0.28, 3: 0.12, 4: 0.05},
    # ---- arka plan (etiketsiz)
    arka_plan_olasilik=0.7,
    komsu_fm_sayi=(0, 3), komsu_fm_guc=(-15.0, 3.0),     # dB, faydalı sinyale göre
    ic_ton_sayi=(0, 4), ic_ton_guc=(-25.0, -5.0),
    bant_boslugu=50e3,                       # arka plan ile faydalı bant arasında en az bu kadar
    # ---- alıcı etkileri
    frekans_kaymasi=2e3, iq_kazanc_db=0.5, iq_faz_derece=3.0,
    dc_oran=(0.0, 0.03),
    kenar_baslangic=(0.80, 0.90),            # fs/2'nin oranı olarak; buradan sonra düşüş
    kenar_derinlik_db=(2.0, 8.0),
    adc_rms=(0.02, 0.30),                    # 8 bit ADC'de sinyalin kullandığı seviye (gerçekte ~0.02)
    oran=(0.70, 0.15, 0.15),
)
ETIKETLER = ["AWGN", "NBI", "DARBELI", "CHIRP"]


# ======================================================== yardımcılar
def db2lin(x): return 10.0 ** (x / 10.0)
def guc(x): return float(np.mean(np.abs(x) ** 2))
def guce_ayarla(x, P): return x * np.sqrt(P / max(guc(x), 1e-20))


@lru_cache(maxsize=None)
def rc_filtre(beta, sps, span=8):
    t = np.arange(-span * sps, span * sps + 1) / sps
    h = np.sinc(t) * np.cos(np.pi * beta * t)
    payda = 1 - (2 * beta * t) ** 2
    tekil = np.isclose(payda, 0)
    h[~tekil] /= payda[~tekil]
    h[tekil] = np.pi / 4 * np.sinc(1 / (2 * beta))
    return h / np.sqrt(np.sum(h ** 2))


def fm_sinyal(rng, a, sapma, fc=0.0):
    """Sesi 1-3 tonla taklit edilen FM yayını. Bant (Carson) = 2*(sapma + en yüksek ses frekansı)."""
    N, fs = a["N"], a["fs"]
    n = np.arange(N)
    k = int(rng.integers(1, 4))
    fm = rng.uniform(*a["fm_ses"], k)
    m = np.sum(rng.uniform(0.3, 1, k)[:, None] *
               np.sin(2 * np.pi * fm[:, None] * n / fs + rng.uniform(0, 2 * np.pi, k)[:, None]), 0)
    m /= max(np.max(np.abs(m)), 1e-9)
    faz = 2 * np.pi * (fc * n / fs + sapma * np.cumsum(m) / fs) + rng.uniform(0, 2 * np.pi)
    return np.exp(1j * faz), 2 * (sapma + fm.max())


def faydali_sinyal(rng, a):
    N, fs = a["N"], a["fs"]
    mod = rng.choice(list(a["mod_olasilik"]), p=list(a["mod_olasilik"].values()))
    fc = rng.uniform(-a["merkez_kayma"], a["merkez_kayma"])
    if mod == "FM":
        sapma = rng.uniform(*a["fm_sapma"])
        s, bant = fm_sinyal(rng, a, sapma, fc)
        bilgi = dict(mod=mod, fm_sapma_hz=round(sapma))
    else:
        sps = int(rng.choice(a["sps_secenek"]))
        h = rc_filtre(a["beta"], sps)
        n_sem = N // sps + 3 * (len(h) // sps) + 4
        if mod == "QPSK":
            sem = (rng.choice([-1, 1], n_sem) + 1j * rng.choice([-1, 1], n_sem)) / np.sqrt(2)
        else:
            sem = rng.choice([-1, 1], n_sem).astype(complex)
        yuk = np.zeros(n_sem * sps, complex); yuk[::sps] = sem
        s = np.convolve(yuk, h, mode="same")
        bas = rng.integers(len(h), len(s) - N - len(h))
        s = s[bas:bas + N] * np.exp(2j * np.pi * fc * np.arange(N) / fs)
        bant = fs / sps * (1 + a["beta"])
        bilgi = dict(mod=mod, sps=sps)
    bilgi.update(faydali_merkez_hz=round(fc), faydali_bant_hz=round(bant))
    return guce_ayarla(s, 1.0), fc, bant / 2, bilgi


# ======================================================== etiketli bozucular
def nbi(rng, a, fc, yb, P_min=0.0):
    N, fs = a["N"], a["fs"]; n = np.arange(N)
    M = int(rng.integers(a["nbi_ton"][0], a["nbi_ton"][1] + 1))
    f = fc + rng.uniform(-0.9 * yb, 0.9 * yb, M)          # BANT İÇİ
    i = np.sum(rng.uniform(0.5, 1, M)[:, None] *
               np.exp(1j * (2 * np.pi * f[:, None] * n / fs + rng.uniform(0, 2 * np.pi, M)[:, None])), 0)
    sir = rng.uniform(*a["nbi_sir"])
    P = max(db2lin(-sir), P_min * M)
    return guce_ayarla(i, P), dict(nbi_ton=M, nbi_f_hz=f.round(0).tolist(), nbi_sir_db=round(sir, 2),
                                   nbi_etkin_sir_db=round(-10 * np.log10(P), 2))


def chirp(rng, a, fc, yb, P_min=0.0):
    N, fs = a["N"], a["fs"]; t = np.arange(N) / fs; T = N / fs
    sinir = 0.95 * fs / 2
    for _ in range(100):                                    # faydalı banttan geçen bir tarama bul
        B = rng.uniform(*a["chirp_bant"]); yon = rng.choice([-1, 1])
        f0 = rng.uniform(-sinir, sinir); f1 = f0 + yon * B
        if abs(f1) <= sinir and min(f0, f1) <= fc + yb and max(f0, f1) >= fc - yb:
            break
    sir = rng.uniform(*a["chirp_sir"])
    i = np.exp(1j * (2 * np.pi * (f0 * t + 0.5 * (yon * B / T) * t ** 2) + rng.uniform(0, 2 * np.pi)))
    P = max(db2lin(-sir), P_min)
    return guce_ayarla(i, P), dict(chirp_f0_hz=round(f0), chirp_bant_hz=round(yon * B),
                                   chirp_sir_db=round(sir, 2), chirp_etkin_sir_db=round(-10 * np.log10(P), 2))


def darbeli(rng, a, P_ref):
    N = a["N"]
    p = rng.uniform(*a["darbe_p"])
    b = rng.random(N) < p
    if not b.any():
        b[rng.integers(0, N)] = True
    maske = np.zeros(N, bool)
    for k in np.flatnonzero(b):
        maske[k:k + int(rng.integers(a["darbe_uzunluk"][0], a["darbe_uzunluk"][1] + 1))] = True
    g_db = rng.uniform(*a["darbe_guc"])
    s2 = P_ref * db2lin(g_db)
    g = np.sqrt(s2 / 2) * (rng.standard_normal(N) + 1j * rng.standard_normal(N))
    return g * maske, dict(darbe_p=round(p, 4), darbe_guc_db=round(g_db, 2), darbe_ornek=int(maske.sum()))


# ======================================================== arka plan (etiketsiz)
def arka_plan(rng, a, fc, yb):
    N, fs = a["N"], a["fs"]; n = np.arange(N)
    x = np.zeros(N, complex); bilgi = dict(komsu_fm=0, ic_ton=0)
    if rng.random() > a["arka_plan_olasilik"]:
        return x, bilgi
    sinir = 0.95 * fs / 2
    for _ in range(int(rng.integers(a["komsu_fm_sayi"][0], a["komsu_fm_sayi"][1] + 1))):
        sapma = rng.uniform(5e3, 75e3)
        yb_k = sapma + 15e3
        alt = fc + yb + a["bant_boslugu"] + yb_k                 # faydalı bandın sağı
        ust = sinir - yb_k
        taraf = rng.choice([-1, 1])
        if taraf < 0:
            alt, ust = -sinir + yb_k, fc - yb - a["bant_boslugu"] - yb_k
        if alt >= ust:
            continue
        s, _ = fm_sinyal(rng, a, sapma, rng.uniform(alt, ust))
        x += guce_ayarla(s, db2lin(rng.uniform(*a["komsu_fm_guc"])))
        bilgi["komsu_fm"] += 1
    for _ in range(int(rng.integers(a["ic_ton_sayi"][0], a["ic_ton_sayi"][1] + 1))):
        taraf = rng.choice([-1, 1])
        alt, ust = (fc + yb + a["bant_boslugu"], sinir) if taraf > 0 else (-sinir, fc - yb - a["bant_boslugu"])
        if alt >= ust:
            continue
        f = rng.uniform(alt, ust)
        x += np.sqrt(db2lin(rng.uniform(*a["ic_ton_guc"]))) * np.exp(1j * (2 * np.pi * f * n / fs + rng.uniform(0, 6.3)))
        bilgi["ic_ton"] += 1
    return x, bilgi


# ======================================================== alıcı (RTL-SDR) etkileri
def alici_etkileri(rng, a, x):
    N, fs = a["N"], a["fs"]; n = np.arange(N)
    df = rng.uniform(-a["frekans_kaymasi"], a["frekans_kaymasi"])
    x = x * np.exp(1j * (2 * np.pi * df * n / fs + rng.uniform(0, 2 * np.pi)))
    # I/Q kazanç ve faz dengesizliği
    g = db2lin(rng.uniform(-a["iq_kazanc_db"], a["iq_kazanc_db"]) / 2)
    ph = np.deg2rad(rng.uniform(-a["iq_faz_derece"], a["iq_faz_derece"]))
    I, Q = x.real * g, (x.imag * np.cos(ph) + x.real * np.sin(ph)) / g
    x = I + 1j * Q
    # DC noktası
    dc = rng.uniform(*a["dc_oran"]) * np.sqrt(guc(x))
    x = x + dc * np.exp(1j * rng.uniform(0, 2 * np.pi))
    # Bant kenarında düşüş (alıcının kendi filtresi)
    f = np.fft.fftfreq(N, 1 / fs)
    fk = rng.uniform(*a["kenar_baslangic"]) * fs / 2
    der = rng.uniform(*a["kenar_derinlik_db"])
    u = np.clip((np.abs(f) - fk) / (fs / 2 - fk), 0, 1)
    x = np.fft.ifft(np.fft.fft(x) * 10 ** (-der * u ** 2 / 20))
    # 8 bit ADC
    seviye = rng.uniform(*a["adc_rms"])
    x = x / np.sqrt(guc(x)) * seviye
    x = (np.clip(np.round(x.real * 127), -128, 127) + 1j * np.clip(np.round(x.imag * 127), -128, 127)) / 127
    return x, dict(df_hz=round(df), iq_kazanc_lin=round(float(g), 4), iq_faz_derece=round(float(np.rad2deg(ph)), 2),
                   dc_oran=round(dc, 4), kenar_baslangic_hz=round(fk), kenar_derinlik_db=round(der, 2),
                   adc_rms=round(seviye, 3))


# ======================================================== bir pencere
def etiket_sec(rng, a):
    k = rng.choice(list(a["k_olasilik"]), p=list(a["k_olasilik"].values()))
    y = np.zeros(4, np.uint8); y[rng.choice(4, size=k, replace=False)] = 1
    return y


def tek_pencere(idx, a, ana_tohum):
    rng = np.random.default_rng([ana_tohum, idx])
    y = etiket_sec(rng, a)
    s, fc, yb, meta = faydali_sinyal(rng, a)
    meta = dict(idx=idx, **meta)
    x = s.copy()
    snr = rng.uniform(*(a["snr_awgn"] if y[0] else a["snr_taban"]))     # bant içi SNR
    B = max(2 * yb, a["olcum_bandi_min"])
    Pn = db2lin(-snr) * a["fs"] / B          # bütün banttaki gürültü gücü (faydalı sinyal gücü = 1)
    P_min = Pn / a["fs"] * a["olcum_bandi_min"] * db2lin(a["bozucu_gurultu_ustu_db"])
    if y[1]:
        i, m = nbi(rng, a, fc, yb, P_min); x += i; meta.update(m)
    if y[3]:
        i, m = chirp(rng, a, fc, yb, P_min); x += i; meta.update(m)
    ap, m = arka_plan(rng, a, fc, yb); x += ap; meta.update(m)
    if y[2]:
        i, m = darbeli(rng, a, 1.0 + Pn); x += i; meta.update(m)
    x += np.sqrt(Pn / 2) * (rng.standard_normal(a["N"]) + 1j * rng.standard_normal(a["N"]))
    meta["snr_bant_ici_db"] = round(snr, 2)
    meta["snr_toplam_db"] = round(-10 * np.log10(Pn), 2)
    meta["olcum_bandi_hz"] = round(B)
    x, m = alici_etkileri(rng, a, x); meta.update(m)
    x = x / np.sqrt(guc(x))
    meta["etiket"] = y.tolist()
    return x.astype(np.complex64), y, meta


def spektrogram(x, L=64, R=16, eps=1e-10):
    w = np.hanning(L).astype(np.float32)
    M = (len(x) - L) // R + 1
    cer = np.stack([x[m * R:m * R + L] * w for m in range(M)], axis=1)
    X = np.fft.fftshift(np.fft.fft(cer, axis=0), axes=0)
    return 10 * np.log10(np.abs(X) ** 2 + eps).astype(np.float32)


def ayir(n, oran, tohum):
    p = np.random.default_rng(tohum).permutation(n)
    a, b = int(oran[0] * n), int((oran[0] + oran[1]) * n)
    return {"egitim": np.sort(p[:a]), "dogrulama": np.sort(p[a:b]), "test": np.sort(p[b:])}


# ======================================================== örnek resim
def ornek_ciz(klasor):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    X = np.load(f"{klasor}/iq.npy"); Y = np.load(f"{klasor}/etiket.npy")
    meta = [json.loads(s) for s in open(f"{klasor}/meta.jsonl", encoding="utf-8")]
    hedef = [("Temiz (arka planlı)", [0, 0, 0, 0], lambda m: m["komsu_fm"] > 0),
             ("Temiz (QPSK/BPSK faydalı)", [0, 0, 0, 0], lambda m: m["mod"] != "FM"),
             ("AWGN", [1, 0, 0, 0], None), ("NBI (bant içi)", [0, 1, 0, 0], None),
             ("Darbeli", [0, 0, 1, 0], None), ("Chirp", [0, 0, 0, 1], None),
             ("NBI + Darbeli", [0, 1, 1, 0], None), ("Dördü birden", [1, 1, 1, 1], None)]
    fs = AYAR["fs"]
    fig, ax = plt.subplots(2, 4, figsize=(17, 7.5))
    kullanilan = set()
    for a_, (ad, y, kosul) in zip(ax.ravel(), hedef):
        aday = [i for i in np.flatnonzero((Y == y).all(1))
                if (kosul is None or kosul(meta[i])) and i not in kullanilan]
        if not aday:
            a_.set_title(f"{ad}: örnek yok"); continue
        i = int(aday[0]); m = meta[i]; kullanilan.add(i)
        a_.imshow(spektrogram(X[i]), aspect="auto", origin="lower", cmap="viridis",
                  extent=[0, AYAR["N"] / fs * 1e3, -fs / 2e6, fs / 2e6])
        a_.set_title(f"{ad}\n{m['mod']}, bant {m['faydali_bant_hz'] / 1e3:.0f} kHz, "
                     f"arka plan FM={m['komsu_fm']}", fontsize=9)
        a_.set_xlabel("Zaman (ms)"); a_.set_ylabel("Frekans (MHz)")
    fig.suptitle("Sentetik veri v3 – örnek pencereler (AWGN = bant içi SNR)"); fig.tight_layout()
    fig.savefig(f"{klasor}/ornek_spektrogramlar_v3.png", dpi=110)
    print("Kaydedildi:", f"{klasor}/ornek_spektrogramlar_v3.png")


# ======================================================== ana akış
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adet", type=int, default=2000)
    ap.add_argument("--cikis", default="veri_v3_deneme")
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--ornek", default=None, help="Bu klasördeki veriden örnek resim çiz")
    arg = ap.parse_args()
    if arg.ornek:
        return ornek_ciz(arg.ornek)

    os.makedirs(arg.cikis, exist_ok=True)
    t0 = time.time()
    X = np.empty((arg.adet, AYAR["N"]), np.complex64)
    Y = np.empty((arg.adet, 4), np.uint8)
    with open(os.path.join(arg.cikis, "meta.jsonl"), "w", encoding="utf-8") as f:
        for i in range(arg.adet):
            X[i], Y[i], m = tek_pencere(i, AYAR, arg.tohum)
            f.write(json.dumps(m, ensure_ascii=False) + "\n")
            if (i + 1) % 10000 == 0:
                print(f"  {i + 1} / {arg.adet}")
    np.save(os.path.join(arg.cikis, "iq.npy"), X)
    np.save(os.path.join(arg.cikis, "etiket.npy"), Y)
    np.savez(os.path.join(arg.cikis, "ayrim.npz"), **ayir(arg.adet, AYAR["oran"], arg.tohum))
    with open(os.path.join(arg.cikis, "ayar.json"), "w", encoding="utf-8") as f:
        json.dump(dict(AYAR, k_olasilik={str(k): v for k, v in AYAR["k_olasilik"].items()},
                       surum="v3", tohum=arg.tohum, adet=arg.adet, etiketler=ETIKETLER),
                  f, indent=2, ensure_ascii=False)
    sure = time.time() - t0
    print(f"{arg.adet} pencere, {sure:.1f} s  ({arg.adet / sure:.0f} pencere/s)")
    print("Etiket oranları   :", {k: round(float(v), 3) for k, v in zip(ETIKETLER, Y.mean(0))})
    print("Bozucu sayısı     :", np.bincount(Y.sum(1), minlength=5).tolist(), " (0,1,2,3,4 bozucu)")


if __name__ == "__main__":
    main()