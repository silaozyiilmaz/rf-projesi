"""
ELM401 - Çok etiketli 2D-CNN eğitimi (İP-2)
==========================================
Model: Rapor Tablo 3.2 - 4 evrişim bloğu (Conv-BN-ReLU-MaxPool), global ortalama havuzlama,
4 çıkış (AWGN, NBI, DARBELI, CHIRP), her çıkış ayrı sigmoid. ~98 bin parametre.
Giriş: 1024 örneklik I/Q penceresinden STFT (Hann, L=64, R=16) -> 64 x 61 dB spektrogram.
Ek olarak 2. kanal: frekans konumu (modelin "bu çizgi faydalı bandın içinde mi?" sorusunu
cevaplayabilmesi için; etiket tanımı bant içi/dışı ayrımına dayanıyor).

Kullanım:
    py egit.py                                  (veri_v2 ile tam eğitim)
    py egit.py --egitim_adet 10000 --epok 10    (daha az örnekle)
    py egit.py --egri                           (10k / 30k / 70k öğrenme eğrisi)
    py egit.py --hizli                          (5 dakikalık deneme: 5000 örnek, 3 tur)

Ekran kartı (CUDA) varsa kendiliğinden kullanılır; yoksa işlemciyle çalışır.
"""
import argparse, json, os, time
import numpy as np
import torch
import torch.nn as nn

ETIKETLER = ["AWGN", "NBI", "DARBELI", "CHIRP"]


# ======================================================== spektrogram (toplu, hızlı)
class Spektrogram(nn.Module):
    """I/Q -> (B, 2, 64, 61): kanal 0 = dB spektrogram (pencere başına standartlaştırılmış),
    kanal 1 = frekans konumu (-1 ... +1)."""
    def __init__(self, L=64, R=16):
        super().__init__()
        self.L, self.R = L, R
        self.register_buffer("w", torch.hann_window(L, periodic=False))
        self.register_buffer("konum", torch.linspace(-1, 1, L).view(1, 1, L, 1))

    def forward(self, x):                                   # x: (B, 1024) complex64
        cer = x.unfold(1, self.L, self.R) * self.w          # (B, 61, 64)
        X = torch.fft.fftshift(torch.fft.fft(cer, dim=-1), dim=-1)
        S = 10 * torch.log10(X.real ** 2 + X.imag ** 2 + 1e-10)
        S = S.transpose(1, 2).unsqueeze(1)                  # (B, 1, 64, 61)
        m = S.mean(dim=(2, 3), keepdim=True); s = S.std(dim=(2, 3), keepdim=True) + 1e-6
        S = (S - m) / s
        return torch.cat([S, self.konum.expand(S.shape[0], 1, self.L, S.shape[3])], dim=1)


def blok(gir, cik):
    return nn.Sequential(nn.Conv2d(gir, cik, 3, padding=1, bias=False), nn.BatchNorm2d(cik),
                         nn.ReLU(inplace=True), nn.MaxPool2d(2))


class Model(nn.Module):
    def __init__(self, C=4):
        super().__init__()
        self.spek = Spektrogram()
        self.govde = nn.Sequential(blok(2, 16), blok(16, 32), blok(32, 64), blok(64, 128))
        self.havuz = nn.AdaptiveAvgPool2d(1)
        self.cikis = nn.Linear(128, C)

    def forward(self, x):
        return self.cikis(self.havuz(self.govde(self.spek(x))).flatten(1))   # ham değerler (logit)


# ======================================================== ölçütler
def olcutler(y, p, esik=0.5):
    t = (p >= esik).astype(np.uint8)
    f1 = {}
    for c, ad in enumerate(ETIKETLER):
        tp = int(((t[:, c] == 1) & (y[:, c] == 1)).sum())
        fp = int(((t[:, c] == 1) & (y[:, c] == 0)).sum())
        fn = int(((t[:, c] == 0) & (y[:, c] == 1)).sum())
        f1[ad] = 2 * tp / max(2 * tp + fp + fn, 1)
    return dict(f1=f1, makro_f1=float(np.mean(list(f1.values()))),
                tam_eslesme=float((t == y).all(1).mean()), hamming=float((t != y).mean()))


@torch.no_grad()
def tahmin(model, X, idx, cihaz, batch=1024):
    model.eval(); P = []
    for i in range(0, len(idx), batch):
        xb = torch.from_numpy(X[idx[i:i + batch]]).to(cihaz)
        P.append(torch.sigmoid(model(xb)).cpu().numpy())
    return np.concatenate(P)


# ======================================================== bir eğitim
def egit(veri, egitim_adet, epok, batch, lr, tohum, cikis, cihaz, sessiz=False):
    torch.manual_seed(tohum); np.random.seed(tohum)
    X = np.load(f"{veri}/iq.npy", mmap_mode="r")
    Y = np.load(f"{veri}/etiket.npy").astype(np.float32)
    ay = np.load(f"{veri}/ayrim.npz")
    tr, va, te = ay["egitim"], ay["dogrulama"], ay["test"]
    if egitim_adet and egitim_adet < len(tr):
        tr = np.sort(np.random.default_rng(tohum).choice(tr, egitim_adet, replace=False))
    X = np.ascontiguousarray(X)                              # belleğe al (hız için)

    model = Model().to(cihaz)
    n_par = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epok)
    kayip_f = nn.BCEWithLogitsLoss()
    print(f"Cihaz: {cihaz} | Parametre: {n_par:,} | Eğitim: {len(tr)}  Doğrulama: {len(va)}  Test: {len(te)}")

    os.makedirs(cikis, exist_ok=True)
    gecmis, en_iyi = [], -1
    rng = np.random.default_rng(tohum)
    for e in range(1, epok + 1):
        model.train(); t0 = time.time(); top = 0.0
        sira = rng.permutation(tr)
        for i in range(0, len(sira), batch):
            b = np.sort(sira[i:i + batch])
            xb = torch.from_numpy(X[b]).to(cihaz); yb = torch.from_numpy(Y[b]).to(cihaz)
            kayip = kayip_f(model(xb), yb)
            opt.zero_grad(); kayip.backward(); opt.step()
            top += kayip.item() * len(b)
        sch.step()
        o = olcutler(Y[va].astype(np.uint8), tahmin(model, X, va, cihaz))
        gecmis.append(dict(epok=e, kayip=top / len(tr), dogrulama_makro_f1=o["makro_f1"]))
        isaret = ""
        if o["makro_f1"] > en_iyi:
            en_iyi = o["makro_f1"]; torch.save(model.state_dict(), f"{cikis}/model.pt"); isaret = "  <- en iyi, kaydedildi"
        print(f"Tur {e:2d}/{epok} | kayıp {top / len(tr):.4f} | doğrulama makro-F1 {o['makro_f1']:.3f} | "
              f"{time.time() - t0:.0f} s{isaret}")

    # ---- final sınavı (test) en iyi modelle
    model.load_state_dict(torch.load(f"{cikis}/model.pt", map_location=cihaz))
    Pt = tahmin(model, X, te, cihaz); yt = Y[te].astype(np.uint8)
    sonuc = olcutler(yt, Pt)
    # bozucu sayısına göre (gerçek hayatta çok bozucu bir arada olacak)
    k = yt.sum(1)
    sonuc["bozucu_sayisina_gore_tam_eslesme"] = {
        int(j): float(((Pt[k == j] >= 0.5) == yt[k == j]).all(1).mean()) for j in np.unique(k)}
    # faydalı sinyal türüne ve SNR'a göre
    meta = [json.loads(s) for s in open(f"{veri}/meta.jsonl", encoding="utf-8")]
    mod = np.array([meta[i]["mod"] for i in te])
    sonuc["faydali_sinyale_gore_makro_f1"] = {str(m): olcutler(yt[mod == m], Pt[mod == m])["makro_f1"]
                                              for m in np.unique(mod)}
    sonuc.update(egitim_adet=int(len(tr)), epok=epok, parametre=n_par, gecmis=gecmis)
    json.dump(sonuc, open(f"{cikis}/sonuc.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    if not sessiz:
        print("\n" + "=" * 62)
        print("FİNAL SINAVI (test kümesi, modelin hiç görmediği 15.000 pencere)")
        print("=" * 62)
        for ad, v in sonuc["f1"].items():
            print(f"  {ad:8s} F1 = {v:.3f}")
        print(f"  Makro-F1       = {sonuc['makro_f1']:.3f}   (raporda hedef >= 0,90)")
        print(f"  Tam eşleşme    = {sonuc['tam_eslesme']:.3f}   (4 etiketin hepsini doğru bilme oranı)")
        print(f"  Hamming kaybı  = {sonuc['hamming']:.3f}   (yanlış etiket oranı, küçük iyi)")
        print("  Bozucu sayısına göre tam eşleşme:",
              {k: round(v, 3) for k, v in sonuc["bozucu_sayisina_gore_tam_eslesme"].items()})
        print("  Faydalı sinyale göre makro-F1   :",
              {k: round(v, 3) for k, v in sonuc["faydali_sinyale_gore_makro_f1"].items()})
        print(f"\nSonuçlar: {cikis}/sonuc.json   Model: {cikis}/model.pt")
    return sonuc


def egri_ciz(sonuclar, yol):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = [s["egitim_adet"] for s in sonuclar]
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(n, [s["makro_f1"] for s in sonuclar], "o-", label="Makro-F1")
    for ad in ETIKETLER:
        ax.plot(n, [s["f1"][ad] for s in sonuclar], ".--", alpha=.6, label=f"{ad} F1")
    ax.axhline(0.90, color="r", ls=":", label="hedef (0,90)")
    ax.set_xlabel("Eğitim örneği sayısı"); ax.set_ylabel("Test F1"); ax.set_title("Öğrenme eğrisi")
    ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(yol, dpi=130)
    print("Öğrenme eğrisi kaydedildi:", yol)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--veri", default="veri_v2")
    ap.add_argument("--egitim_adet", type=int, default=0, help="0 = hepsi (70.000)")
    ap.add_argument("--epok", type=int, default=12)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--tohum", type=int, default=2026)
    ap.add_argument("--cikis", default=None)
    ap.add_argument("--egri", action="store_true", help="10k/30k/70k öğrenme eğrisi")
    ap.add_argument("--hizli", action="store_true", help="kısa deneme: 5000 örnek, 3 tur")
    a = ap.parse_args()

    cihaz = "cuda" if torch.cuda.is_available() else "cpu"
    if cihaz == "cpu":
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    if a.hizli:
        a.egitim_adet, a.epok = 5000, 3
    if a.egri:
        sonuclar = []
        for n in [10000, 30000, 70000]:
            print(f"\n######## {n} örnekle eğitim ########")
            sonuclar.append(egit(a.veri, n, a.epok, a.batch, a.lr, a.tohum, f"modeller/egri_{n}", cihaz))
        egri_ciz(sonuclar, "modeller/ogrenme_egrisi.png")
        return
    cikis = a.cikis or f"modeller/model_{a.egitim_adet or 'tum'}"
    egit(a.veri, a.egitim_adet, a.epok, a.batch, a.lr, a.tohum, cikis, cihaz)


if __name__ == "__main__":
    main()