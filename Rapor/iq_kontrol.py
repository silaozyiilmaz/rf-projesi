from scipy.io import wavfile
import numpy as np
import matplotlib.pyplot as plt

dosya = r"C:\Users\efnan\OneDrive\Masaüstü\sdrpp_windows_x64\recordings\baseband_101755856Hz_20-30-17_12-10-2026.wav"

fs, veri = wavfile.read(dosya)

print("Örnekleme hızı:", fs, "Hz")
print("Veri boyutu:", veri.shape)
print("Veri tipi:", veri.dtype)

if veri.ndim == 2 and veri.shape[1] == 2:
    I = veri[:, 0].astype(np.float32)
    Q = veri[:, 1].astype(np.float32)

    print("I örnek sayısı:", len(I))
    print("Q örnek sayısı:", len(Q))

    plt.plot(I[:1000], label="I")
    plt.plot(Q[:1000], label="Q")
    plt.xlabel("Örnek")
    plt.ylabel("Genlik")
    plt.title("İlk 1000 I/Q örneği")
    plt.legend()
    plt.grid()
    plt.show()
else:
    print("Veri iki kanallı değil; WAV biçimini ayrıca incelememiz gerekiyor.")