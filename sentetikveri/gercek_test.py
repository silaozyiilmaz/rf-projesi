"""
Eğitilmiş modeli GERÇEK RTL-SDR kayıtlarına uygular.

Kullanım:
    py gercek_test.py rdl_sdr_kayit                 (klasördeki bütün .wav kayıtları)
    py gercek_test.py rdl_sdr_kayit\\antenli3.wav    (tek kayıt)
    py gercek_test.py rdl_sdr_kayit --model modeller\\model_tum\\model.pt

Kayıt 1024 örneklik pencerelere bölünür (her biri 0,5 ms), model her pencere için 4 olasılık verir.
Sonuç: ekranda özet tablo + kaydın yanına "<ad>_model.png" resmi + "<ad>_model.csv" (pencere pencere).
"""
import argparse, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from egit import Model, ETIKETLER          # aynı model yapısı
from gercek_bak import oku                 # aynı wav okuyucu

N = 1024


@torch.no_grad()
def olasiliklar(model, x, batch=2048):
    nb = len(x) // N
    P = []
    for i in range(0, nb, batch):
        p = x[i * N:min(nb, i + batch) * N].reshape(-1, N)
        p = p / np.sqrt(np.mean(np.abs(p) ** 2, axis=1, keepdims=True) + 1e-20)   # sentetikteki gibi
        P.append(torch.sigmoid(model(torch.from_numpy(p.astype(np.complex64)))).numpy())
    return np.concatenate(P)


def incele(yol, model, esik):
    fs, tip, x = oku(yol)
    if abs(fs - 2.048e6) > 1:
        print(f"!! {os.path.basename(yol)}: örnekleme hızı {fs} Hz, model 2.048 MS/s ile eğitildi. Atlanıyor.")
        return
    P = olasiliklar(model, x)
    var = P >= esik
    temiz = ~var.any(1)
    t = np.arange(len(P)) * N / fs

    ad = os.path.splitext(os.path.basename(yol))[0]
    print("\n" + "=" * 64)
    print(f"{ad}   ({len(P)} pencere, {len(P) * N / fs:.1f} s)")
    print("=" * 64)
    print(f"  {'Etiket':10s} {'Var denen pencere':>20s} {'Ortalama olasılık':>20s}")
    for c, e in enumerate(ETIKETLER):
        print(f"  {e:10s} {var[:, c].mean() * 100:18.1f} % {P[:, c].mean():20.3f}")
    print(f"  {'TEMİZ':10s} {temiz.mean() * 100:18.1f} %")
    k = var.sum(1)
    print("  Pencere başına bozucu sayısı:", {int(j): f"%{(k == j).mean() * 100:.1f}" for j in range(5) if (k == j).any()})

    # ---- pencere pencere CSV
    csv = os.path.splitext(yol)[0] + "_model.csv"
    np.savetxt(csv, np.column_stack([t, P]), delimiter=";", fmt="%.4f",
               header="zaman_s;" + ";".join(ETIKETLER), comments="")

    # ---- resim: üstte kaydın spektrogramı, altta 4 olasılığın zamanla değişimi
    fig, ax = plt.subplots(5, 1, figsize=(14, 11), sharex=True,
                           gridspec_kw=dict(height_ratios=[2, 1, 1, 1, 1]))
    f, ts, S = signal.spectrogram(x, fs, window="hann", nperseg=256, noverlap=0, detrend=False,
                                  return_onesided=False, mode="psd")
    S = np.fft.fftshift(S, axes=0).astype(np.float32); f = np.fft.fftshift(f)
    g = max(1, S.shape[1] // 2500)
    S = S[:, : S.shape[1] // g * g].reshape(S.shape[0], -1, g).max(axis=2)
    SdB = 10 * np.log10(S + 1e-15)
    ax[0].imshow(SdB, vmin=np.percentile(SdB, 5), vmax=np.percentile(SdB, 99.9), aspect="auto",
                 origin="lower", cmap="viridis", extent=[0, len(x) / fs, f[0] / 1e6, f[-1] / 1e6])
    ax[0].set_ylabel("Frekans (MHz)"); ax[0].set_title(f"{ad}: kayıt ve modelin kararları")
    # 25 ms'lik (50 pencere) kayan ortalama: ekranda okunabilsin diye
    w = 50
    for c, e in enumerate(ETIKETLER):
        ax[c + 1].plot(t, P[:, c], lw=0.3, alpha=0.35, color="gray")
        if len(P) > w:
            ax[c + 1].plot(t[w - 1:], np.convolve(P[:, c], np.ones(w) / w, "valid"), lw=1.2, color="C%d" % c)
        ax[c + 1].axhline(esik, color="r", ls=":", lw=0.8)
        ax[c + 1].set_ylim(-0.03, 1.03); ax[c + 1].set_ylabel(f"{e}\nolasılığı")
        ax[c + 1].text(0.995, 0.85, f"var: %{var[:, c].mean() * 100:.1f}", transform=ax[c + 1].transAxes,
                       ha="right", fontsize=9, bbox=dict(fc="white", alpha=.7, lw=0))
        ax[c + 1].grid(alpha=.3)
    ax[-1].set_xlabel("Zaman (s)")
    fig.tight_layout()
    png = os.path.splitext(yol)[0] + "_model.png"
    fig.savefig(png, dpi=110); plt.close(fig)
    print(f"  Resim: {png}\n  Tablo: {csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hedef")
    ap.add_argument("--model", default=os.path.join("modeller", "model_tum", "model.pt"))
    ap.add_argument("--esik", type=float, default=0.5)
    a = ap.parse_args()
    if not os.path.isfile(a.model):
        raise SystemExit(f"Model bulunamadı: {a.model}  (önce 'py egit.py' ile eğitin)")
    model = Model(); model.load_state_dict(torch.load(a.model, map_location="cpu")); model.eval()

    hedef = a.hedef.rstrip("\\/")
    if os.path.isdir(hedef):
        wavlar = sorted(f for f in os.listdir(hedef) if f.lower().endswith(".wav"))
        if not wavlar:
            raise SystemExit(f"'{hedef}' içinde .wav yok.")
        for f in wavlar:
            incele(os.path.join(hedef, f), model, a.esik)
    else:
        incele(hedef, model, a.esik)


if __name__ == "__main__":
    main()
    """
Eğitilmiş modeli GERÇEK RTL-SDR kayıtlarına uygular.

Kullanım:
    py gercek_test.py rdl_sdr_kayit                 (klasördeki bütün .wav kayıtları)
    py gercek_test.py rdl_sdr_kayit\\antenli3.wav    (tek kayıt)
    py gercek_test.py rdl_sdr_kayit --model modeller\\model_tum\\model.pt

Kayıt 1024 örneklik pencerelere bölünür (her biri 0,5 ms), model her pencere için 4 olasılık verir.

KARAR YUMUŞATMA (--blok, varsayılan 20 pencere = 10 ms):
  AWGN, NBI ve CHIRP saniyeler/milisaniyeler süren olaylardır; bu yüzden olasılıklar 10 ms'lik
  kayan ortalamayla yumuşatılıp sonra eşikle karşılaştırılır (anlık titremeler elenir).
  DARBELİ gerçekten kısa olduğu için yumuşatılmaz, pencere pencere karar verilir.
  --blok 1 verilirse yumuşatma yapılmaz (eski davranış).
Sonuç: ekranda özet tablo + kaydın yanına "<ad>_model.png" resmi + "<ad>_model.csv" (pencere pencere).
"""
import argparse, os
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

from egit import Model, ETIKETLER          # aynı model yapısı
from gercek_bak import oku                 # aynı wav okuyucu

N = 1024


@torch.no_grad()
def olasiliklar(model, x, batch=2048):
    nb = len(x) // N
    P = []
    for i in range(0, nb, batch):
        p = x[i * N:min(nb, i + batch) * N].reshape(-1, N)
        p = p / np.sqrt(np.mean(np.abs(p) ** 2, axis=1, keepdims=True) + 1e-20)   # sentetikteki gibi
        P.append(torch.sigmoid(model(torch.from_numpy(p.astype(np.complex64)))).numpy())
    return np.concatenate(P)


YUMUSAK = [0, 1, 3]          # AWGN, NBI, CHIRP (DARBELI hariç)


def yumusat(P, blok):
    S = P.copy()
    if blok > 1:
        for c in YUMUSAK:
            S[:, c] = np.convolve(P[:, c], np.ones(blok) / blok, "same")
    return S


def incele(yol, model, esik, blok):
    fs, tip, x = oku(yol)
    if abs(fs - 2.048e6) > 1:
        print(f"!! {os.path.basename(yol)}: örnekleme hızı {fs} Hz, model 2.048 MS/s ile eğitildi. Atlanıyor.")
        return
    P = olasiliklar(model, x)
    Y = yumusat(P, blok)
    var_ham = P >= esik
    var = Y >= esik
    temiz = ~var.any(1)
    t = np.arange(len(P)) * N / fs

    ad = os.path.splitext(os.path.basename(yol))[0]
    print("\n" + "=" * 64)
    print(f"{ad}   ({len(P)} pencere, {len(P) * N / fs:.1f} s)   karar bloğu: {blok} pencere = {blok * N / fs * 1e3:.0f} ms")
    print("=" * 64)
    print(f"  {'Etiket':10s} {'VAR (yumuşatılmış)':>20s} {'(ham, 0,5 ms)':>16s}")
    for c, e in enumerate(ETIKETLER):
        print(f"  {e:10s} {var[:, c].mean() * 100:18.1f} % {var_ham[:, c].mean() * 100:14.1f} %")
    print(f"  {'TEMİZ':10s} {temiz.mean() * 100:18.1f} % {(~var_ham.any(1)).mean() * 100:14.1f} %")
    k = var.sum(1)
    print("  Pencere başına bozucu sayısı:", {int(j): f"%{(k == j).mean() * 100:.1f}" for j in range(5) if (k == j).any()})

    # ---- pencere pencere CSV
    csv = os.path.splitext(yol)[0] + "_model.csv"
    np.savetxt(csv, np.column_stack([t, P, Y]), delimiter=";", fmt="%.4f",
               header="zaman_s;" + ";".join(ETIKETLER) + ";" + ";".join(e + "_yumusak" for e in ETIKETLER),
               comments="")

    # ---- resim: üstte kaydın spektrogramı, altta 4 olasılığın zamanla değişimi
    fig, ax = plt.subplots(5, 1, figsize=(14, 11), sharex=True,
                           gridspec_kw=dict(height_ratios=[2, 1, 1, 1, 1]))
    f, ts, S = signal.spectrogram(x, fs, window="hann", nperseg=256, noverlap=0, detrend=False,
                                  return_onesided=False, mode="psd")
    S = np.fft.fftshift(S, axes=0).astype(np.float32); f = np.fft.fftshift(f)
    g = max(1, S.shape[1] // 2500)
    S = S[:, : S.shape[1] // g * g].reshape(S.shape[0], -1, g).max(axis=2)
    SdB = 10 * np.log10(S + 1e-15)
    ax[0].imshow(SdB, vmin=np.percentile(SdB, 5), vmax=np.percentile(SdB, 99.9), aspect="auto",
                 origin="lower", cmap="viridis", extent=[0, len(x) / fs, f[0] / 1e6, f[-1] / 1e6])
    ax[0].set_ylabel("Frekans (MHz)"); ax[0].set_title(f"{ad}: kayıt ve modelin kararları")
    for c, e in enumerate(ETIKETLER):
        ax[c + 1].plot(t, P[:, c], lw=0.3, alpha=0.35, color="gray")
        ax[c + 1].plot(t, Y[:, c], lw=1.0, color="C%d" % c)
        ax[c + 1].axhline(esik, color="r", ls=":", lw=0.8)
        ax[c + 1].set_ylim(-0.03, 1.03); ax[c + 1].set_ylabel(f"{e}\nolasılığı")
        ax[c + 1].text(0.995, 0.85, f"var: %{var[:, c].mean() * 100:.1f}", transform=ax[c + 1].transAxes,
                       ha="right", fontsize=9, bbox=dict(fc="white", alpha=.7, lw=0))
        ax[c + 1].grid(alpha=.3)
    ax[-1].set_xlabel("Zaman (s)")
    fig.tight_layout()
    png = os.path.splitext(yol)[0] + "_model.png"
    fig.savefig(png, dpi=110); plt.close(fig)
    print(f"  Resim: {png}\n  Tablo: {csv}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("hedef")
    ap.add_argument("--model", default=os.path.join("modeller", "model_tum", "model.pt"))
    ap.add_argument("--esik", type=float, default=0.5)
    ap.add_argument("--blok", type=int, default=20, help="karar yumuşatma (pencere). 1 = yok")
    a = ap.parse_args()
    if not os.path.isfile(a.model):
        raise SystemExit(f"Model bulunamadı: {a.model}  (önce 'py egit.py' ile eğitin)")
    model = Model(); model.load_state_dict(torch.load(a.model, map_location="cpu")); model.eval()

    hedef = a.hedef.rstrip("\\/")
    if os.path.isdir(hedef):
        wavlar = sorted(f for f in os.listdir(hedef) if f.lower().endswith(".wav"))
        if not wavlar:
            raise SystemExit(f"'{hedef}' içinde .wav yok.")
        for f in wavlar:
            incele(os.path.join(hedef, f), model, a.esik, a.blok)
    else:
        incele(hedef, model, a.esik, a.blok)


if __name__ == "__main__":
    main()