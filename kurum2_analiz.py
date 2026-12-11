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

from federe_tcn import MODEL_KAYIT_YOLU, device, fpr_hesapla, modeli_yukle
from on_isleme import df_temizle, etiket_donustur, kurum_dosyalarini_olustur


def dosya_pencere_uret(
    df: pd.DataFrame,
    ozellik_sutunlari: list[str],
    pencere_boyutu: int,
    mean: np.ndarray,
    scale: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    y_raw = etiket_donustur(df)
    df_with_y = df.assign(_target=y_raw)
    df_t = df_temizle(df_with_y, ozellik_sutunlari)

    if len(df_t) < pencere_boyutu:
        return np.empty((0, len(ozellik_sutunlari), pencere_boyutu), dtype=np.float32), np.empty((0,), dtype=np.float32)

    X = df_t[ozellik_sutunlari].to_numpy(dtype=np.float32)
    y_vec = df_t["_target"].to_numpy(dtype=np.float32)

    X_scaled = (X - mean) / scale
    X_w = np.lib.stride_tricks.sliding_window_view(X_scaled, pencere_boyutu, axis=0)
    X_w = np.transpose(X_w, (0, 2, 1)).astype(np.float32)
    y_w = y_vec[pencere_boyutu - 1 :].astype(np.float32)
    return X_w, y_w


def main(senaryo: str = "dengeli", esik: float = 0.5) -> None:
    kok = Path("data")
    plan = kurum_dosyalarini_olustur(kok, kurum_sayisi=3, senaryo=senaryo)
    k2 = plan["Kurum_2"]

    model_mevcut = MODEL_KAYIT_YOLU.exists()
    model, paket = modeli_yukle(MODEL_KAYIT_YOLU) if model_mevcut else (None, None)

    for grup in ("train", "test"):
        print(f"\n=== Kurum_2 ({grup.upper()}) ===")
        for yol in k2[grup]:
            df = pd.read_parquet(yol)
            ozellikler = (
                paket["ozellik_sutunlari"]
                if paket is not None
                else [c for c in df.select_dtypes(include=[np.number]).columns if c != "Label"]
            )
            y = etiket_donustur(df)
            df_t = df_temizle(df, ozellikler)
            y_t = etiket_donustur(df_t) if len(df_t) > 0 else y

            toplam = len(y_t)
            saldiri = int((y_t == 1).sum())
            normal = int((y_t == 0).sum())
            oran = (saldiri / toplam) if toplam > 0 else 0.0

            satir_ozet = (
                f"  {yol.name:<26} | Satır: {toplam:>7} | "
                f"Norm: {normal:>6} | Sald: {saldiri:>6} | Oran: {oran:.4f}"
            )

            if grup == "test" and model is not None and paket is not None:
                mean = paket["scaler_mean"]
                scale = np.where(paket["scaler_scale"] == 0, 1.0, paket["scaler_scale"])
                X_w, y_w = dosya_pencere_uret(
                    df, ozellikler, paket["pencere_boyutu"], mean, scale
                )
                if len(y_w) > 0:
                    model.eval()
                    with torch.no_grad():
                        logits = model(torch.from_numpy(X_w).to(device))
                        probs = torch.sigmoid(logits).cpu().numpy()
                        preds = (probs >= esik).astype(np.float32)

                    cm = confusion_matrix(y_w, preds, labels=[0.0, 1.0])
                    acc = accuracy_score(y_w, preds)
                    prec = precision_score(y_w, preds, zero_division=0)
                    rec = recall_score(y_w, preds, zero_division=0)
                    f1 = f1_score(y_w, preds, zero_division=0)
                    fpr = fpr_hesapla(cm)
                    satir_ozet += (
                        f" || Acc: {acc:.4f} | Rec: {rec:.4f} | F1: {f1:.4f} | FPR: {fpr:.4f}"
                    )

            print(satir_ozet)


if __name__ == "__main__":
    main()