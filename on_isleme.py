from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

ETIKET_SUTUNLARI = {
    "Label",
    "label",
    "Attack",
    "attack",
    "target",
    "Target",
    "class",
    "Class",
}

HARIÇ_SUTUNLAR = {
    "Unnamed: 0",
    "Flow ID",
    "Source IP",
    "Src IP",
    "Destination IP",
    "Dst IP",
    "Source Port",
    "Src Port",
    "Destination Port",
    "Dst Port",
    "Protocol",
    "Timestamp",
    "SimillarHTTP",
    "Inbound",
}


def temiz_ozellik_sutunlari(df: pd.DataFrame) -> list[str]:
    sayisal_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [
        c
        for c in sayisal_cols
        if c not in ETIKET_SUTUNLARI and c not in HARIÇ_SUTUNLAR
    ]


def etiket_donustur(df: pd.DataFrame) -> np.ndarray:
    etiket_col = None
    for c in df.columns:
        if c in ETIKET_SUTUNLARI:
            etiket_col = c
            break
    if etiket_col is None:
        raise ValueError("Veri setinde etiket sütunu bulunamadı.")

    raw = df[etiket_col]
    if pd.api.types.is_numeric_dtype(raw):
        return (raw.to_numpy(dtype=np.float32) != 0).astype(np.float32)

    metin = raw.astype(str).str.strip().str.upper()
    return (~metin.isin({"BENIGN", "NORMAL", "0", "0.0"})).to_numpy(dtype=np.float32)


def df_temizle(df: pd.DataFrame, ozellik_sutunlari: list[str]) -> pd.DataFrame:
    temiz = df.copy()
    for col in ozellik_sutunlari:
        temiz[col] = pd.to_numeric(temiz[col], errors="coerce")
        temiz[col] = temiz[col].replace([np.inf, -np.inf], np.nan)
    temiz = temiz.dropna(subset=ozellik_sutunlari).reset_index(drop=True)
    return temiz


def federe_scaler_olustur(
    kurum_train_dosyalari: dict[str, list[Path]],
    ozellik_sutunlari: list[str],
) -> StandardScaler:
    toplam_n = 0
    toplam_mean: np.ndarray | None = None
    toplam_var: np.ndarray | None = None

    for _, dosyalar in kurum_train_dosyalari.items():
        parcalar = []
        for yol in dosyalar:
            df = df_temizle(pd.read_parquet(yol), ozellik_sutunlari)
            if len(df) > 0:
                parcalar.append(df[ozellik_sutunlari].to_numpy(dtype=np.float64))

        if not parcalar:
            continue

        X_k = np.vstack(parcalar)
        n_k = X_k.shape[0]
        mean_k = np.mean(X_k, axis=0)
        var_k = np.var(X_k, axis=0, ddof=0)

        if toplam_mean is None:
            toplam_n = n_k
            toplam_mean = mean_k
            toplam_var = var_k
        else:
            yeni_n = toplam_n + n_k
            yeni_mean = (toplam_n * toplam_mean + n_k * mean_k) / yeni_n
            yeni_var = (
                toplam_n * (toplam_var + (toplam_mean - yeni_mean) ** 2)
                + n_k * (var_k + (mean_k - yeni_mean) ** 2)
            ) / yeni_n

            toplam_n = yeni_n
            toplam_mean = yeni_mean
            toplam_var = yeni_var

    if toplam_mean is None or toplam_var is None or toplam_n == 0:
        raise RuntimeError("Ölçekleyici istatistikleri hesaplanamadı.")

    scale = np.sqrt(np.maximum(toplam_var, 1e-12))
    scaler = StandardScaler()
    scaler.mean_ = toplam_mean.astype(np.float32)
    scaler.var_ = toplam_var.astype(np.float32)
    scaler.scale_ = scale.astype(np.float32)
    scaler.n_features_in_ = len(ozellik_sutunlari)
    scaler.n_samples_seen_ = int(toplam_n)
    return scaler


def dosya_pencerele(
    dosya_yollari: list[Path],
    ozellik_sutunlari: list[str],
    pencere_boyutu: int = 10,
    scaler: StandardScaler | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    X_parcalar = []
    y_parcalar = []

    for yol in dosya_yollari:
        df = pd.read_parquet(yol)
        y_raw = etiket_donustur(df)
        df = df.assign(_target=y_raw)
        df = df_temizle(df, ozellik_sutunlari)

        if len(df) < pencere_boyutu:
            continue

        X_mat = df[ozellik_sutunlari].to_numpy(dtype=np.float32)
        y_vec = df["_target"].to_numpy(dtype=np.float32)

        if scaler is not None:
            X_mat = scaler.transform(X_mat).astype(np.float32)

        X_w = np.lib.stride_tricks.sliding_window_view(X_mat, pencere_boyutu, axis=0)
        X_w = np.transpose(X_w, (0, 2, 1)).astype(np.float32)
        y_w = y_vec[pencere_boyutu - 1 :].astype(np.float32)

        X_parcalar.append(X_w)
        y_parcalar.append(y_w)

    if not X_parcalar:
        raise RuntimeError(
            f"Verilen dosyalardan pencere üretilemedi: {[p.name for p in dosya_yollari]}"
        )

    return np.concatenate(X_parcalar, axis=0), np.concatenate(y_parcalar, axis=0)


def _saldiri_adi_cikar(dosya: Path) -> str:
    kok_ad = dosya.stem
    for ek in ("-training", "-testing", "_training", "_testing", "-train", "-test", "_train", "_test"):
        if kok_ad.lower().endswith(ek):
            return kok_ad[: -len(ek)].lower()
    return kok_ad.lower()


def kurum_dosyalarini_olustur(
    veri_klasoru: Path,
    kurum_sayisi: int = 3,
    senaryo: str = "dengeli",
) -> dict[str, dict[str, list[Path]]]:
    alt_klasorler = sorted(
        [p for p in veri_klasoru.iterdir() if p.is_dir() and not p.name.startswith(".")]
    )
    if alt_klasorler:
        kurum_plan = {}
        for k_dir in alt_klasorler:
            train_d = sorted(k_dir.glob("*train*.parquet"))
            test_d = sorted(k_dir.glob("*test*.parquet"))
            if not train_d and not test_d:
                tum = sorted(k_dir.glob("*.parquet"))
                ayrac = max(1, int(len(tum) * 0.8))
                train_d, test_d = tum[:ayrac], tum[ayrac:]
            kurum_plan[k_dir.name] = {"train": train_d, "test": test_d}
        return kurum_plan

    tum_parquet = sorted(veri_klasoru.glob("*.parquet"))
    if not tum_parquet:
        raise FileNotFoundError(f"'{veri_klasoru}' içinde .parquet dosyası bulunamadı.")

    train_dosyalar = [
        p for p in tum_parquet if "training" in p.stem.lower() or "train" in p.stem.lower()
    ]
    test_dosyalar = [
        p for p in tum_parquet if "testing" in p.stem.lower() or "test" in p.stem.lower()
    ]

    kalan = [
        p for p in tum_parquet if p not in train_dosyalar and p not in test_dosyalar
    ]
    for idx, p in enumerate(kalan):
        if idx % 2 == 0:
            train_dosyalar.append(p)
        else:
            test_dosyalar.append(p)

    kurum_plan: dict[str, dict[str, list[Path]]] = {
        f"Kurum_{i + 1}": {"train": [], "test": []} for i in range(kurum_sayisi)
    }

    if senaryo == "dengeli":
        # Her saldırı türünün train ve test dosyalarını ayrı ayrı sıralayıp sırayla kurumlara dağıt
        saldiri_gruplari: dict[str, dict[str, list[Path]]] = {}
        for p in sorted(train_dosyalar):
            s_adi = _saldiri_adi_cikar(p)
            saldiri_gruplari.setdefault(s_adi, {"train": [], "test": []})["train"].append(p)
        for p in sorted(test_dosyalar):
            s_adi = _saldiri_adi_cikar(p)
            saldiri_gruplari.setdefault(s_adi, {"train": [], "test": []})["test"].append(p)

        tr_sayac = 0
        te_sayac = 0
        for s_adi in sorted(saldiri_gruplari.keys()):
            for p in saldiri_gruplari[s_adi]["train"]:
                k_adi = f"Kurum_{(tr_sayac % kurum_sayisi) + 1}"
                kurum_plan[k_adi]["train"].append(p)
                tr_sayac += 1
            for p in saldiri_gruplari[s_adi]["test"]:
                k_adi = f"Kurum_{(te_sayac % kurum_sayisi) + 1}"
                kurum_plan[k_adi]["test"].append(p)
                te_sayac += 1
    elif senaryo == "unseen":
        for idx, p in enumerate(sorted(train_dosyalar)):
            k_adi = f"Kurum_{(idx % kurum_sayisi) + 1}"
            kurum_plan[k_adi]["train"].append(p)
        for idx, p in enumerate(sorted(test_dosyalar)):
            k_adi = f"Kurum_{(idx % kurum_sayisi) + 1}"
            kurum_plan[k_adi]["test"].append(p)
    else:
        raise ValueError(f"Geçersiz senaryo: '{senaryo}'. 'dengeli' veya 'unseen' kullanın.")

    for k_adi, d in kurum_plan.items():
        if not d["train"] and test_dosyalar:
            d["train"].append(test_dosyalar[0])
        if not d["test"] and train_dosyalar:
            d["test"].append(train_dosyalar[0])

    return kurum_plan


def veri_hazirla(
    veri_klasoru: str = "data",
    pencere_boyutu: int = 10,
    batch_size: int = 512,
    device: torch.device | None = None,
    senaryo: str = "dengeli",
) -> dict:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    kok = Path(veri_klasoru)
    if not kok.exists():
        raise FileNotFoundError(f"Veri klasörü bulunamadı: '{veri_klasoru}'")

    kurum_dosyalari = kurum_dosyalarini_olustur(kok, kurum_sayisi=3, senaryo=senaryo)
    kurum_adlari = list(kurum_dosyalari.keys())

    ozellik_sutunlari: list[str] | None = None
    for k_adi in kurum_adlari:
        adaylar = kurum_dosyalari[k_adi]["train"] + kurum_dosyalari[k_adi]["test"]
        if adaylar:
            ornek_df = pd.read_parquet(adaylar[0])
            ozellik_sutunlari = temiz_ozellik_sutunlari(ornek_df)
            if ozellik_sutunlari:
                break

    if not ozellik_sutunlari:
        raise RuntimeError("Özellik sütunları belirlenemedi.")

    kurum_train_dosyalari = {
        k_adi: kurum_dosyalari[k_adi]["train"] for k_adi in kurum_adlari
    }
    scaler = federe_scaler_olustur(kurum_train_dosyalari, ozellik_sutunlari)

    kurum_train_loader: dict[str, DataLoader] = {}
    kurum_test_veri: dict[str, tuple[torch.Tensor, np.ndarray]] = {}
    kurum_ornek_sayisi: dict[str, int] = {}

    print(f"=== VERİ HAZIRLIK ÖZETİ (SENARYO: {senaryo.upper()}) ===")
    for k_adi in kurum_adlari:
        X_tr, y_tr = dosya_pencerele(
            kurum_dosyalari[k_adi]["train"],
            ozellik_sutunlari,
            pencere_boyutu=pencere_boyutu,
            scaler=scaler,
        )
        X_te, y_te = dosya_pencerele(
            kurum_dosyalari[k_adi]["test"],
            ozellik_sutunlari,
            pencere_boyutu=pencere_boyutu,
            scaler=scaler,
        )

        train_ds = TensorDataset(
            torch.from_numpy(X_tr).float(),
            torch.from_numpy(y_tr).float(),
        )
        kurum_train_loader[k_adi] = DataLoader(
            train_ds, batch_size=batch_size, shuffle=True
        )
        kurum_test_veri[k_adi] = (torch.from_numpy(X_te).float().to(device), y_te)
        kurum_ornek_sayisi[k_adi] = len(y_tr)

        saldiri_oran = float(np.mean(y_te)) if len(y_te) > 0 else 0.0
        print(
            f"  {k_adi:<12} | Train: {len(y_tr):>7} | Test: {len(y_te):>7} | "
            f"Test saldırı oranı: {saldiri_oran:.4f}"
        )

    return {
        "senaryo": senaryo,
        "kurum_adlari": kurum_adlari,
        "ozellik_sutunlari": ozellik_sutunlari,
        "pencere_boyutu": pencere_boyutu,
        "scaler": scaler,
        "kurum_train_loader": kurum_train_loader,
        "kurum_test_veri": kurum_test_veri,
        "kurum_ornek_sayisi": kurum_ornek_sayisi,
    }


if __name__ == "__main__":
    veri_hazirla()