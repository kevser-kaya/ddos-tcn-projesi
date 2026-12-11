from pathlib import Path
import numpy as np
import pandas as pd

veri_klasoru = Path("data")
dosyalar = sorted(veri_klasoru.glob("*.parquet"))

tum_etiketler = {}
toplam_satir = 0
sutun_setleri = set()
inf_veya_nan_sayisi = 0

for d in dosyalar:
    df = pd.read_parquet(d)
    toplam_satir += len(df)
    sutun_setleri.add(tuple(df.columns))

    sayisal = df.select_dtypes(include=[np.number])
    inf_veya_nan_sayisi += int(np.isinf(sayisal.to_numpy()).sum() + sayisal.isna().sum().sum())

    for etiket, adet in df["Label"].value_counts().items():
        tum_etiketler[etiket] = tum_etiketler.get(etiket, 0) + int(adet)

print("Toplam dosya sayısı:", len(dosyalar))
print("Toplam satır sayısı:", toplam_satir)
print("Farklı sütun listesi sayısı:", len(sutun_setleri))
print("Toplam NaN veya Inf hücre sayısı:", inf_veya_nan_sayisi)
print("\nTüm dosyalardaki Label dağılımı:")
for k, v in sorted(tum_etiketler.items(), key=lambda x: -x[1]):
    print(f"  {k}: {v}")