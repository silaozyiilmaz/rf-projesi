"""
Gerçek RTL-SDR kaydını (SDR++ baseband .wav) inceler.

Kullanım:
    py gercek_bak.py kayit.wav

Ekrana kaydın bilgilerini yazar, kaydın yanına "<dosya>_inceleme.png" resmini kaydeder.
"""
import sys, os
import numpy as np
from scipy.io import wavfile
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HEDEF_FS = 2.048e6


def oku(yol):
    fs, v = wavfile.read(yol, mmap=True)
    if v.ndim != 2 or v.shape[1] != 2:
        sys.exit("HATA: Dosya iki kanallı (I ve Q) değil. SDR++'ta kayıt modu 'Baseband' olmalı.")
    tip = v.dtype
    v = np.asarray(v[: int(fs * 10)])          # en fazla ilk 10 saniye (bellek için)
    if tip == np.uint8:
        I, Q = (v[:, 0] - 127.5) / 127.5, (v[:, 1] - 127.5) / 127.5
    elif tip == np.int8:
        I, Q = v[:, 0] / 128.0, v[:, 1] / 128.0
    elif tip == np.int16:
        I, Q = v[:, 0] / 32768.0, v[:, 1] / 32768.0
    else:
        I, Q = v[:, 0].astype(np.float32), v[:, 1].astype(np.float32)
    return fs, tip, (I + 1j * Q).astype(np.complex64)


def pencere_spektrogram(x, L=64, R=16):
    """Sentetik veriyle BİREBİR aynı işlem (64 x 61)."""
    x = x / np.sqrt(np.mean(np.abs(x) ** 2))
    w = np.hanning(L)
    M = (len(x) - L) // R + 1
    cer = np.stack([x[m * R:m * R + L] * w for m in range(M)], axis=1)
    X = np.fft.fftshift(np.fft.fft(cer, axis=0), axes=0)
    return 10 * np.log10(np.abs(X) ** 2 + 1e-10)


def main():
    if len(sys.argv) < 2:
        sys.exit("Kullanım: py gercek_bak.py KLASOR   veya   py gercek_bak.py kayit.wav")
    hedef = sys.argv[1].rstrip("\\/")
    if os.path.isdir(hedef):
        wavlar = sorted(f for f in os.listdir(hedef) if f.lower().endswith(".wav"))
        if not wavlar:
            print(f"'{hedef}' klasöründe hiç .wav dosyası YOK.")
            print("Klasörde şunlar var:", os.listdir(hedef) or "(boş)")
            print("SDR++ kayıtları genelde sdrpp_windows_x64\\recordings klasöründedir; oradan buraya kopyalayın.")
            return
        print(f"{len(wavlar)} kayıt bulundu, sırayla inceleniyor...")
        for f in wavlar:
            incele(os.path.join(hedef, f))
    elif os.path.isfile(hedef):
        incele(hedef)
    else:
        print(f"'{hedef}' bulunamadı. Klasör adını doğru yazdığınızdan emin olun.")


def incele(yol):
    fs, tip, x = oku(yol)
    toplam_ornek = os.path.getsize(yol) // (2 * np.dtype(tip).itemsize)

    # ---------------- 1) Kimlik bilgileri
    print("=" * 60)
    print("Dosya              :", os.path.basename(yol))
    print("Örnekleme hızı     :", fs, "Hz", "  -> TAMAM" if abs(fs - HEDEF_FS) < 1 else
          f"  -> DİKKAT: sentetik veri {HEDEF_FS:.0f} Hz, bu kayıt farklı!")
    print("Sayı tipi          :", tip)
    print(f"Süre (yaklaşık)    : {toplam_ornek / fs:.1f} s")

    # ---------------- 2) Sağlık kontrolleri
    dc = np.mean(x)
    rms = np.sqrt(np.mean(np.abs(x) ** 2))
    tepe = np.max(np.abs(np.concatenate([x.real, x.imag])))
    doyma = np.mean((np.abs(x.real) > 0.99) | (np.abs(x.imag) > 0.99)) * 100
    print(f"Ortalama güç (RMS) : {rms:.3f}   (çok küçükse ~0.01 altı: kazanç düşük)")
    print(f"Tepe değer         : {tepe:.3f}   (1'e çok yakınsa: kazanç yüksek)")
    print(f"Doyma oranı        : %{doyma:.2f}  (%0.1 üstüyse kazancı düşürün)")
    print(f"DC kayması         : {abs(dc) / rms * 100:.1f} %  (ortadaki parlak nokta)")
    print("=" * 60)

    # ---------------- 3) Resim
    fig = plt.figure(figsize=(14, 8))
    # a) Genel spektrogram (ilk 1 s)
    a = fig.add_subplot(2, 3, (1, 2))
    parca = x[: int(fs)]
    f, t, S = signal.spectrogram(parca, fs, window="hann", nperseg=1024, noverlap=512, detrend=False,
                                 return_onesided=False, mode="psd")
    S = np.fft.fftshift(S, axes=0); f = np.fft.fftshift(f)
    SdB = 10 * np.log10(S + 1e-15)
    a.imshow(SdB, vmin=np.percentile(SdB, 5), vmax=np.percentile(SdB, 99.9), aspect="auto", origin="lower", cmap="viridis",
             extent=[t[0], t[-1], f[0] / 1e6, f[-1] / 1e6])
    a.set_title("Genel görünüm (ilk 1 saniye)"); a.set_xlabel("Zaman (s)"); a.set_ylabel("Frekans (MHz, merkeze göre)")
    # b) Ortalama spektrum
    b = fig.add_subplot(2, 3, 3)
    f2, P = signal.welch(x, fs, nperseg=4096, detrend=False, return_onesided=False)
    b.plot(np.fft.fftshift(f2) / 1e6, 10 * np.log10(np.fft.fftshift(P) + 1e-15), lw=0.8)
    b.set_title("Ortalama spektrum"); b.set_xlabel("Frekans (MHz)"); b.set_ylabel("Güç (dB)"); b.grid(alpha=.3)
    # c) Modelin göreceği biçimde 3 rastgele pencere
    rng = np.random.default_rng(0)
    for k in range(3):
        bas = int(rng.integers(0, len(x) - 1024))
        c = fig.add_subplot(2, 3, 4 + k)
        c.imshow(pencere_spektrogram(x[bas:bas + 1024]), aspect="auto", origin="lower", cmap="viridis",
                 extent=[0, 1024 / fs * 1e3, -fs / 2e6, fs / 2e6])
        c.set_title(f"Modelin göreceği pencere #{k + 1}"); c.set_xlabel("Zaman (ms)"); c.set_ylabel("Frekans (MHz)")
    fig.suptitle(os.path.basename(yol)); fig.tight_layout()
    cikis = os.path.splitext(yol)[0] + "_inceleme.png"
    fig.savefig(cikis, dpi=110)
    print("Resim kaydedildi:", cikis)


if __name__ == "__main__":
    main()