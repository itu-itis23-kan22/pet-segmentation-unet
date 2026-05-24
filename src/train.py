import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from dataset import OxfordPetDataset
from model import UNet

# Yollar script konumuna göre — cwd'den bağımsız
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

# --- Hiperparametreler ---
ROOT        = PROJECT_ROOT
IMG_SIZE    = 256
BATCH_SIZE  = 8
LR          = 1e-4
EPOCHS      = 2
VAL_RATIO   = 0.1
SEED        = 42
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
SAVE_PATH   = os.path.join(PROJECT_ROOT, "checkpoints", "best_model.pth")


def dice_loss(pred, target, eps=1e-6):
    """
    Soft Dice Loss — sınıf dengesizliğinde BCE'ye göre daha kararlı.

    Args:
        pred   (torch.Tensor): Sigmoid sonrası tahmin, [B, 1, H, W].
        target (torch.Tensor): Binary maske, [B, H, W].
        eps    (float): Sıfıra bölmeyi önler.

    Returns:
        torch.Tensor: Skaler loss değeri.
    """
    pred   = pred.squeeze(1)           # [B, H, W]
    inter  = (pred * target).sum(dim=(1, 2))
    denom  = pred.sum(dim=(1, 2)) + target.sum(dim=(1, 2))  # |A| + |B|
    dice   = (2 * inter + eps) / (denom + eps)
    return 1 - dice.mean()


def train_one_epoch(model, loader, optimizer, criterion, device, epoch=None, epochs=None):
    """Bir epoch eğitim yapar, ortalama loss döndürür."""
    model.train()
    total_loss = 0.0

    desc = f"Train {epoch}/{epochs}" if epoch is not None else "Train"
    pbar = tqdm(loader, desc=desc, leave=False)
    for images, masks in pbar:
        images = images.to(device)
        masks  = masks.to(device).float()

        optimizer.zero_grad()
        logits = model(images)                     # [B, 1, H, W]
        preds  = torch.sigmoid(logits)

        loss = criterion(logits.squeeze(1), masks) + dice_loss(preds, masks)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.4f}")

    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, criterion, device, eps=1e-6):
    """Validasyon setinde loss, pixel accuracy ve IoU hesaplar."""
    model.eval()
    total_loss = 0.0
    correct = total = 0
    inter_sum = union_sum = 0.0

    for images, masks in tqdm(loader, desc="Val", leave=False):
        images = images.to(device)
        masks  = masks.to(device).float()

        logits = model(images)
        preds  = torch.sigmoid(logits)

        loss = criterion(logits.squeeze(1), masks) + dice_loss(preds, masks)
        total_loss += loss.item()

        binary_preds = (preds.squeeze(1) > 0.5).float()
        correct += (binary_preds == masks).sum().item()
        total   += masks.numel()

        inter_sum += (binary_preds * masks).sum().item()
        union_sum += ((binary_preds + masks) >= 1).sum().item()

    iou = (inter_sum + eps) / (union_sum + eps)
    return total_loss / len(loader), correct / total, iou


def main():
    print(f"Device: {DEVICE}")

    # Tekrarlanabilirlik
    torch.manual_seed(SEED)

    # Dataset
    full_ds = OxfordPetDataset(root=ROOT, split="trainval", img_size=IMG_SIZE)
    val_size   = int(len(full_ds) * VAL_RATIO)
    train_size = len(full_ds) - val_size
    generator = torch.Generator().manual_seed(SEED)
    train_ds, val_ds = random_split(full_ds, [train_size, val_size], generator=generator)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=2)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Model
    model     = UNet(in_channels=3, out_channels=1).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3, factor=0.5)
    criterion = nn.BCEWithLogitsLoss()

    os.makedirs(os.path.dirname(SAVE_PATH), exist_ok=True)

    best_val_loss = float("inf")

    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, DEVICE, epoch, EPOCHS)
        val_loss, val_acc, val_iou = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step(val_loss)

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | "
              f"Val Loss: {val_loss:.4f} | "
              f"Val Acc: {val_acc*100:.2f}% | "
              f"Val IoU: {val_iou:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"  → Model kaydedildi: {SAVE_PATH}")

    print("Eğitim tamamlandı.")


if __name__ == "__main__":
    main()
