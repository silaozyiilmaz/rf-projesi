import numpy as np, json

X = np.load("veri_v0/iq.npy")
Y = np.load("veri_v0/etiket.npy")

print("Sinyal dizisinin boyutu:", X.shape)   # (2000, 1024) bekliyoruz
print("Etiket dizisinin boyutu:", Y.shape)   # (2000, 4) bekliyoruz
print()

satirlar = open("veri_v0/meta.jsonl", encoding="utf-8").readlines()
for i in range(5):
    m = json.loads(satirlar[i])
    print(f"Pencere {i}: etiket = {Y[i].tolist()}   [AWGN, NBI, DARBELI, CHIRP]")
    print("   ilk 3 örnek (I + jQ):", np.round(X[i][:3], 3))
    print("   ayarlar:", m)
    print()