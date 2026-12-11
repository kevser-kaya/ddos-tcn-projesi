from pathlib import Path
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import weight_norm

from on_isleme import veri_hazirla

SEED = 42
MODEL_KAYIT_YOLU = Path("modeller/federe_tcn.pt")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def tohum_sifirla(seed: int = SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fpr_hesapla(cm: np.ndarray) -> float:
    if cm.size < 4:
        return 0.0
    tn, fp, _, _ = cm.ravel()
    payda = tn + fp
    return float(fp / payda) if payda > 0 else 0.0


class Chomp1d(nn.Module):
    def __init__(self, chomp_size: int):
        super().__init__()
        self.chomp_size = chomp_size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.chomp_size == 0:
            return x
        return x[:, :, : -self.chomp_size].contiguous()


class TemporalBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int,
        dilation: int,
        padding: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.conv1 = weight_norm(
            nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp1 = Chomp1d(padding)
        self.relu1 = nn.ReLU()
        self.drop1 = nn.Dropout(dropout)

        self.conv2 = weight_norm(
            nn.Conv1d(
                out_channels,
                out_channels,
                kernel_size,
                stride=stride,
                padding=padding,
                dilation=dilation,
            )
        )
        self.chomp2 = Chomp1d(padding)
        self.relu2 = nn.ReLU()
        self.drop2 = nn.Dropout(dropout)

        self.net = nn.Sequential(
            self.conv1,
            self.chomp1,
            self.relu1,
            self.drop1,
            self.conv2,
            self.chomp2,
            self.relu2,
            self.drop2,
        )
        self.downsample = (
            nn.Conv1d(in_channels, out_channels, 1)
            if in_channels != out_channels
            else None
        )
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.net(x)
        res = x if self.downsample is None else self.downsample(x)
        return self.relu(out + res)


class DDoSTCN(nn.Module):
    def __init__(
        self,
        num_features: int,
        channels: int = 64,
        kernel_size: int = 3,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.dropout = dropout

        layers = []
        num_levels = 2
        for i in range(num_levels):
            dilation = 2**i
            in_ch = num_features if i == 0 else channels
            padding = (kernel_size - 1) * dilation
            layers.append(
                TemporalBlock(
                    in_ch,
                    channels,
                    kernel_size=kernel_size,
                    stride=1,
                    dilation=dilation,
                    padding=padding,
                    dropout=dropout,
                )
            )
        self.tcn = nn.Sequential(*layers)
        self.classifier = nn.Sequential(
            nn.Linear(channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_t = x.transpose(1, 2)
        h = self.tcn(x_t)
        son_adim = h[:, :, -1]
        return self.classifier(son_adim).squeeze(-1)


def yerel_egit(
    global_model: DDoSTCN,
    train_loader,
    epochs: int = 2,
    lr: float = 1e-3,
    num_features: int | None = None,
    channels: int | None = None,
    kernel_size: int | None = None,
    dropout: float | None = None,
) -> tuple[dict[str, torch.Tensor], float]:
    if num_features is None:
        num_features = global_model.tcn[0].conv1.weight.shape[1]
    channels = global_model.channels if channels is None else channels
    kernel_size = global_model.kernel_size if kernel_size is None else kernel_size
    dropout = global_model.dropout if dropout is None else dropout

    yerel_model = DDoSTCN(
        num_features=num_features,
        channels=channels,
        kernel_size=kernel_size,
        dropout=dropout,
    ).to(device)
    yerel_model.load_state_dict(global_model.state_dict())
    yerel_model.train()

    optimizer = torch.optim.Adam(yerel_model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss()

    toplam_loss = 0.0
    adim_sayisi = 0

    for _ in range(epochs):
        for X_b, y_b in train_loader:
            X_b, y_b = X_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            cikti = yerel_model(X_b)
            loss = criterion(cikti, y_b)
            loss.backward()
            optimizer.step()

            toplam_loss += float(loss.item())
            adim_sayisi += 1

    ort_loss = toplam_loss / max(1, adim_sayisi)
    state_cpu = {k: v.detach().cpu() for k, v in yerel_model.state_dict().items()}
    return state_cpu, ort_loss


def fedavg_birlestir(
    agirlik_listesi: list[dict[str, torch.Tensor]],
    ornek_sayilari: list[int],
) -> dict[str, torch.Tensor]:
    toplam_ornek = sum(ornek_sayilari)
    if toplam_ornek <= 0:
        raise ValueError("Toplam örnek sayısı sıfırdan büyük olmalı.")

    birlesik_state: dict[str, torch.Tensor] = {}
    anahtarlar = agirlik_listesi[0].keys()

    for anahtar in anahtarlar:
        agirlirli_toplam = None
        for state, n_ornek in zip(agirlik_listesi, ornek_sayilari):
            katsayi = n_ornek / toplam_ornek
            tensor_f = state[anahtar].float() * katsayi
            agirlirli_toplam = (
                tensor_f if agirlirli_toplam is None else agirlirli_toplam + tensor_f
            )
        birlesik_state[anahtar] = agirlirli_toplam.to(agirlik_listesi[0][anahtar].dtype)

    return birlesik_state


def degerlendir(
    model: nn.Module,
    kurum_test_veri: dict[str, tuple[torch.Tensor, np.ndarray]],
    kurum_adlari: list[str],
    esik: float = 0.5,
) -> dict:
    model.eval()
    criterion = nn.BCEWithLogitsLoss()

    tum_gercek = []
    tum_tahmin = []
    kurum_rapor = {}

    with torch.no_grad():
        for k_adi in kurum_adlari:
            X_te, y_te = kurum_test_veri[k_adi]
            y_t_tensor = torch.from_numpy(y_te).float().to(device)
            logits = model(X_te)
            loss = float(criterion(logits, y_t_tensor).item())

            olasilik = torch.sigmoid(logits).cpu().numpy()
            y_pred = (olasilik >= esik).astype(np.float32)

            tum_gercek.append(y_te)
            tum_tahmin.append(y_pred)

            cm_k = confusion_matrix(y_te, y_pred, labels=[0.0, 1.0])
            kurum_rapor[k_adi] = {
                "loss": loss,
                "acc": accuracy_score(y_te, y_pred),
                "prec": precision_score(y_te, y_pred, zero_division=0),
                "rec": recall_score(y_te, y_pred, zero_division=0),
                "f1": f1_score(y_te, y_pred, zero_division=0),
                "fpr": fpr_hesapla(cm_k),
                "cm": cm_k,
            }

    g_all = np.concatenate(tum_gercek)
    p_all = np.concatenate(tum_tahmin)
    cm_genel = confusion_matrix(g_all, p_all, labels=[0.0, 1.0])
    genel = {
        "acc": accuracy_score(g_all, p_all),
        "prec": precision_score(g_all, p_all, zero_division=0),
        "rec": recall_score(g_all, p_all, zero_division=0),
        "f1": f1_score(g_all, p_all, zero_division=0),
        "fpr": fpr_hesapla(cm_genel),
        "cm": cm_genel,
    }
    return {"kurum": kurum_rapor, "genel": genel}


def modeli_kaydet(
    model: DDoSTCN,
    hazir_veri: dict,
    kayit_yolu: Path = MODEL_KAYIT_YOLU,
) -> Path:
    kayit_yolu.parent.mkdir(parents=True, exist_ok=True)
    scaler = hazir_veri["scaler"]
    paket = {
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "num_features": len(hazir_veri["ozellik_sutunlari"]),
        "channels": model.channels,
        "kernel_size": model.kernel_size,
        "dropout": model.dropout,
        "pencere_boyutu": hazir_veri["pencere_boyutu"],
        "senaryo": hazir_veri.get("senaryo", "dengeli"),
        "ozellik_sutunlari": hazir_veri["ozellik_sutunlari"],
        "scaler_mean": scaler.mean_.astype(np.float32),
        "scaler_scale": scaler.scale_.astype(np.float32),
    }
    torch.save(paket, kayit_yolu)
    return kayit_yolu


def modeli_yukle(kayit_yolu: Path = MODEL_KAYIT_YOLU) -> tuple[DDoSTCN, dict]:
    if not kayit_yolu.exists():
        raise FileNotFoundError(
            f"Kayıtlı model bulunamadı: '{kayit_yolu}'. Önce `python federe_tcn.py` çalıştırın."
        )
    paket = torch.load(kayit_yolu, map_location=device, weights_only=False)
    model = DDoSTCN(
        num_features=paket["num_features"],
        channels=paket.get("channels", 64),
        kernel_size=paket.get("kernel_size", 3),
        dropout=paket.get("dropout", 0.2),
    ).to(device)
    model.load_state_dict({k: v.to(device) for k, v in paket["model_state_dict"].items()})
    model.eval()
    return model, paket


def main(
    tur_sayisi: int = 10,
    yerel_epoch: int = 2,
    lr: float = 1e-3,
    senaryo: str = "dengeli",
) -> None:
    tohum_sifirla(SEED)
    hazir = veri_hazirla(
        veri_klasoru="data",
        pencere_boyutu=10,
        batch_size=512,
        device=device,
        senaryo=senaryo,
    )

    kurum_adlari = hazir["kurum_adlari"]
    num_features = len(hazir["ozellik_sutunlari"])
    kurum_train_loader = hazir["kurum_train_loader"]
    kurum_test_veri = hazir["kurum_test_veri"]
    kurum_ornek_sayisi = hazir["kurum_ornek_sayisi"]

    global_model = DDoSTCN(
        num_features=num_features,
        channels=64,
        kernel_size=3,
        dropout=0.2,
    ).to(device)

    en_iyi_f1 = -1.0
    en_iyi_tur = 0
    en_iyi_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

    print("\n=== FEDERE TCN EĞİTİMİ (FEDAVG) ===")
    for tur in range(1, tur_sayisi + 1):
        agirliklar = []
        ornekler = []
        for k_adi in kurum_adlari:
            state, _ = yerel_egit(
                global_model,
                kurum_train_loader[k_adi],
                epochs=yerel_epoch,
                lr=lr,
            )
            agirliklar.append(state)
            ornekler.append(kurum_ornek_sayisi[k_adi])

        yeni_state = fedavg_birlestir(agirliklar, ornekler)
        global_model.load_state_dict({k: v.to(device) for k, v in yeni_state.items()})

        rapor = degerlendir(global_model, kurum_test_veri, kurum_adlari)
        g = rapor["genel"]
        k2_f1 = rapor["kurum"].get("Kurum_2", {}).get("f1", 0.0)
        print(
            f"Tur {tur}/{tur_sayisi} -> Genel Acc: {g['acc']:.4f} | "
            f"Prec: {g['prec']:.4f} | Rec: {g['rec']:.4f} | F1: {g['f1']:.4f} | "
            f"FPR: {g['fpr']:.4f} | K2_F1: {k2_f1:.4f}"
        )

        if g["f1"] > en_iyi_f1:
            en_iyi_f1 = float(g["f1"])
            en_iyi_tur = tur
            en_iyi_state = {k: v.detach().cpu().clone() for k, v in global_model.state_dict().items()}

    global_model.load_state_dict({k: v.to(device) for k, v in en_iyi_state.items()})
    kaydedilen_yol = modeli_kaydet(global_model, hazir, MODEL_KAYIT_YOLU)
    print(f"\nEn iyi tur ({en_iyi_tur}/{tur_sayisi}, Genel F1: {en_iyi_f1:.4f}) kaydedildi: {kaydedilen_yol}")

    final_rapor = degerlendir(global_model, kurum_test_veri, kurum_adlari)
    print("\n=== KURUM BAZLI FİNAL SONUÇLARI ===")
    for k_adi, m in final_rapor["kurum"].items():
        print(
            f"  {k_adi:<12} | Loss: {m['loss']:.4f} | Acc: {m['acc']:.4f} | "
            f"Prec: {m['prec']:.4f} | Rec: {m['rec']:.4f} | F1: {m['f1']:.4f} | FPR: {m['fpr']:.4f}"
        )
        print(f"    CM: {m['cm'].tolist()}")

    fg = final_rapor["genel"]
    print(
        f"\nGENEL FINAL -> Acc: {fg['acc']:.4f} | Prec: {fg['prec']:.4f} | "
        f"Rec: {fg['rec']:.4f} | F1: {fg['f1']:.4f} | FPR: {fg['fpr']:.4f}"
    )
    print(f"GENEL CM: {fg['cm'].tolist()}")


if __name__ == "__main__":
    main()