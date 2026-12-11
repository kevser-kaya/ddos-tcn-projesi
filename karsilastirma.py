import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from federe_tcn import (
    MODEL_KAYIT_YOLU,
    SEED,
    DDoSTCN,
    degerlendir,
    device,
    fpr_hesapla,
    modeli_yukle,
    tohum_sifirla,
)
from on_isleme import df_temizle, veri_hazirla


def yerel_model_egit(
    train_loader: DataLoader,
    num_features: int,
    epochs: int = 5,
    lr: float = 1e-3,
    channels: int = 64,
    kernel_size: int = 3,
    dropout: float = 0.2,
) -> DDoSTCN:
    model = DDoSTCN(
        num_features=num_features,
        channels=channels,
        kernel_size=kernel_size,
        dropout=dropout,
    ).to(device)
    model.train()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    for _ in range(epochs):
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            cikti = model(X_b)
            loss = criterion(cikti, y_b)
            loss.backward()
            optimizer.step()

    model.eval()
    return model


def merkezi_model_egit(
    kurum_train_loader: dict[str, DataLoader],
    kurum_adlari: list[str],
    num_features: int,
    batch_size: int = 512,
    epochs: int = 5,
    lr: float = 1e-3,
    channels: int = 64,
    kernel_size: int = 3,
    dropout: float = 0.2,
) -> DDoSTCN:
    datasets = [kurum_train_loader[k].dataset for k in kurum_adlari]
    birlesik_loader = DataLoader(
        ConcatDataset(datasets), batch_size=batch_size, shuffle=True
    )
    return yerel_model_egit(
        birlesik_loader,
        num_features=num_features,
        epochs=epochs,
        lr=lr,
        channels=channels,
        kernel_size=kernel_size,
        dropout=dropout,
    )


def dis_parquet_tahmin(
    parquet_yolu: str,
    model_yolu: Path = MODEL_KAYIT_YOLU,
    esik: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    model, paket = modeli_yukle(model_yolu)
    pencere_boyutu = paket["pencere_boyutu"]
    ozellik_sutunlari = paket["ozellik_sutunlari"]
    mean = paket["scaler_mean"]
    scale = np.where(paket["scaler_scale"] == 0, 1.0, paket["scaler_scale"])

    df = pd.read_parquet(parquet_yolu)
    mevcut_ozellikler = [c for c in ozellik_sutunlari if c in df.columns]
    if len(mevcut_ozellikler) != len(ozellik_sutunlari):
        eksik = sorted(set(ozellik_sutunlari) - set(mevcut_ozellikler))
        raise ValueError(f"Parquet dosyasında eksik özellik sütunları var: {eksik}")

    df = df_temizle(df, ozellik_sutunlari)

    if len(df) < pencere_boyutu:
        raise ValueError(
            f"Satır sayısı ({len(df)}) pencere boyutundan ({pencere_boyutu}) küçük."
        )

    X = df[ozellik_sutunlari].to_numpy(dtype=np.float32)
    X_scaled = (X - mean) / scale

    X_w = np.lib.stride_tricks.sliding_window_view(X_scaled, pencere_boyutu, axis=0)
    X_w = np.transpose(X_w, (0, 2, 1)).astype(np.float32)

    with torch.no_grad():
        tens = torch.from_numpy(X_w).to(device)
        olasilik = torch.sigmoid(model(tens)).cpu().numpy()
        tahmin = (olasilik >= esik).astype(np.int64)

    return tahmin, olasilik


def rapor_yazdir(baslik: str, rapor: dict, kurum_adlari: list[str]) -> None:
    print(f"\n=== {baslik} ===")
    for k_adi in kurum_adlari:
        m = rapor["kurum"][k_adi]
        print(
            f"  {k_adi:<12} | Acc: {m['acc']:.4f} | Prec: {m['prec']:.4f} | "
            f"Rec: {m['rec']:.4f} | F1: {m['f1']:.4f} | FPR: {m['fpr']:.4f}"
        )
    g = rapor["genel"]
    print(
        f"  {'GENEL':<12} | Acc: {g['acc']:.4f} | Prec: {g['prec']:.4f} | "
        f"Rec: {g['rec']:.4f} | F1: {g['f1']:.4f} | FPR: {g['fpr']:.4f}"
    )
    print(f"  GENEL CM: {g['cm'].tolist()}")


def ozet_tablo_yazdir(sonuclar: dict[str, dict]) -> None:
    print("\n=== YEREL / MERKEZİ / FEDERE GENEL KIYASLAMA TABLOSU ===")
    print(f"{'Model':<22} | {'Acc':>7} | {'Prec':>7} | {'Rec':>7} | {'F1':>7} | {'FPR':>7}")
    print("-" * 73)
    for ad, rapor in sonuclar.items():
        g = rapor["genel"]
        print(
            f"{ad:<22} | {g['acc']:>7.4f} | {g['prec']:>7.4f} | "
            f"{g['rec']:>7.4f} | {g['f1']:>7.4f} | {g['fpr']:>7.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Yerel, Merkezi ve Federe TCN modellerini karşılaştırır veya kayıtlı modeli çalıştırır."
    )
    parser.add_argument(
        "--parquet",
        type=str,
        default=None,
        help="Dışarıdan test edilecek tek bir .parquet dosya yolu.",
    )
    parser.add_argument(
        "--sadece-federe",
        action="store_true",
        help="Yerel ve merkezi eğitim yapmadan yalnızca kayıtlı Federe TCN modelini değerlendirir.",
    )
    parser.add_argument(
        "--senaryo",
        type=str,
        default="dengeli",
        choices=["dengeli", "unseen"],
        help="Kurum veri dağıtım senaryosu (varsayılan: dengeli).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Yerel ve merkezi modeller için epoch sayısı (varsayılan: 5).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Öğrenme hızı (varsayılan: 1e-3).",
    )
    parser.add_argument(
        "--esik",
        type=float,
        default=0.5,
        help="Saldırı sınıflandırma olasılık eşiği (varsayılan: 0.5).",
    )
    args = parser.parse_args()

    if args.parquet:
        tahmin, olasilik = dis_parquet_tahmin(
            args.parquet, MODEL_KAYIT_YOLU, esik=args.esik
        )
        saldiri_sayisi = int(np.sum(tahmin == 1))
        normal_sayisi = int(np.sum(tahmin == 0))
        print(f"Dosya: {args.parquet}")
        print(
            f"Toplam pencere: {len(tahmin)} | Saldırı (1): {saldiri_sayisi} | "
            f"Normal (0): {normal_sayisi}"
        )
        print(f"Ortalama saldırı olasılığı: {float(np.mean(olasilik)):.4f}")
        return

    tohum_sifirla(SEED)
    hazir = veri_hazirla(
        veri_klasoru="data",
        pencere_boyutu=10,
        batch_size=512,
        device=device,
        senaryo=args.senaryo,
    )

    kurum_adlari = hazir["kurum_adlari"]
    num_features = len(hazir["ozellik_sutunlari"])
    kurum_train_loader = hazir["kurum_train_loader"]
    kurum_test_veri = hazir["kurum_test_veri"]

    federe_model, paket = modeli_yukle(MODEL_KAYIT_YOLU)
    kayitli_senaryo = paket.get("senaryo", "dengeli")
    if kayitli_senaryo != args.senaryo:
        print(
            f"Not: Kayıtlı model '{kayitli_senaryo}' senaryosuyla eğitilmiş; "
            f"şu an '{args.senaryo}' test verisiyle değerlendiriliyor."
        )

    federe_rapor = degerlendir(
        federe_model, kurum_test_veri, kurum_adlari, esik=args.esik
    )
    rapor_yazdir("KAYITLI FEDERE TCN", federe_rapor, kurum_adlari)

    if args.sadece_federe:
        return

    karsilastirma_sonuclari: dict[str, dict] = {
        "Federe TCN (Kayıtlı)": federe_rapor
    }

    for k_adi in kurum_adlari:
        tohum_sifirla(SEED)
        yerel_model = yerel_model_egit(
            kurum_train_loader[k_adi],
            num_features=num_features,
            epochs=args.epochs,
            lr=args.lr,
        )
        yerel_rapor = degerlendir(
            yerel_model, kurum_test_veri, kurum_adlari, esik=args.esik
        )
        rapor_yazdir(f"YEREL TCN ({k_adi})", yerel_rapor, kurum_adlari)
        karsilastirma_sonuclari[f"Yerel TCN ({k_adi})"] = yerel_rapor

    tohum_sifirla(SEED)
    merkezi_model = merkezi_model_egit(
        kurum_train_loader=kurum_train_loader,
        kurum_adlari=kurum_adlari,
        num_features=num_features,
        batch_size=512,
        epochs=args.epochs,
        lr=args.lr,
    )
    merkezi_rapor = degerlendir(
        merkezi_model, kurum_test_veri, kurum_adlari, esik=args.esik
    )
    rapor_yazdir("MERKEZİ TCN", merkezi_rapor, kurum_adlari)
    karsilastirma_sonuclari["Merkezi TCN"] = merkezi_rapor

    ozet_tablo_yazdir(karsilastirma_sonuclari)


if __name__ == "__main__":
    main()