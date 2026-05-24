import os
from PIL import Image
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF
import random
import numpy as np


class OxfordPetDataset(Dataset):
    def __init__(self, root, split="trainval", img_size=256):
        self.img_dir  = os.path.join(root, 'data/images')
        self.mask_dir = os.path.join(root, 'data/annotations/trimaps')
        self.img_size = img_size

        list_file = os.path.join(root, f'data/annotations/{split}.txt')
        self.samples = []

        with open(list_file) as f:
            for line in f:
                name = line.strip().split()[0]  # "Abyssinian_1 1 1 1" → "Abyssinian_1"
                img_path  = os.path.join(self.img_dir,  name + ".jpg")
                mask_path = os.path.join(self.mask_dir, name + ".png")
                if os.path.exists(img_path) and os.path.exists(mask_path):
                    self.samples.append((img_path, mask_path))

        print(f"[Dataset] {split}: {len(self.samples)} örnek yüklendi.")

    def __len__(self):
        """Datasetteki toplam örnek sayısını döndürür."""
        return len(self.samples)

    def transform(self, image, mask):
        """
        Görüntü ve maskeye augmentation + normalizasyon uygular.

        Args:
            image (PIL.Image): RGB görüntü.
            mask  (PIL.Image): Trimap maskesi (1=hayvan, 2=sınır, 3=arka plan).

        Returns:
            image (torch.Tensor): [3, img_size, img_size], normalize edilmiş.
            mask  (torch.Tensor): [img_size, img_size], binary (1=hayvan, 0=diğer).
        """
        # 1. Resize
        image = TF.resize(image, [self.img_size, self.img_size])
        mask  = TF.resize(mask,  [self.img_size, self.img_size],
                          interpolation=TF.InterpolationMode.NEAREST)

        # 2. %50 ihtimalle yatay flip (image ve mask'e aynı anda)
        if random.random() > 0.5:
            image = TF.hflip(image)
            mask  = TF.hflip(mask)

        # 3. image → tensor → normalize
        image = TF.to_tensor(image)
        image = TF.normalize(image, mean=[0.485, 0.456, 0.406],
                                    std=[0.229, 0.224, 0.225])

        # 4. mask → binary tensor (trimap: 1=hayvan, 2=sınır, 3=arka plan → 1=hayvan, 0=diğer)
        mask = torch.from_numpy(np.array(mask)).long()
        mask = (mask == 1).long()

        return image, mask

    def __getitem__(self, idx):
        """
        Verilen indeksteki (görüntü, maske) çiftini döndürür.

        Args:
            idx (int): Örnek indeksi.

        Returns:
            image (torch.Tensor): [3, img_size, img_size]
            mask  (torch.Tensor): [img_size, img_size]
        """
        img_path, mask_path = self.samples[idx]

        image = Image.open(img_path).convert("RGB")
        mask  = Image.open(mask_path)

        image, mask = self.transform(image, mask)

        return image, mask


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    ds = OxfordPetDataset(root=project_root, split="trainval")

    img, mask = ds[0]

    print("Image shape:", img.shape)     # [3, 256, 256] bekliyoruz
    print("Mask shape :", mask.shape)    # [256, 256]
    print("Mask unique:", mask.unique()) # tensor([0, 1])
