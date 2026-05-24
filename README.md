# Oxford-IIIT Pet Segmentation — U-Net

Binary semantic segmentation of pets (foreground vs. background) on the
**Oxford-IIIT Pet** dataset, trained from scratch with a custom U-Net in
PyTorch.

## Results

After **20 epochs** on a Colab T4 GPU:

| Metric            | Value  |
|-------------------|--------|
| Validation IoU    | **0.834** |
| Validation Acc.   | **94.5 %** |
| Validation Loss   | 0.27 |
| Parameters        | ~31 M |
| Training time     | ~12 min (T4) |

Both train and validation losses decrease smoothly together — no
overfitting, and the curves still slope down at epoch 20, so additional
epochs would likely push IoU further.

## Project structure

```
pet-segmentation-unet/
├── src/
│   ├── dataset.py     # OxfordPetDataset (trimap → binary mask)
│   ├── model.py       # U-Net implementation
│   └── train.py       # Local training entry-point
├── notebooks/
│   ├── main.ipynb         # Exploration / scratchpad
│   └── train_colab.ipynb  # Self-contained Colab training notebook
├── data/                  # Oxford-IIIT Pet dataset (gitignored)
│   ├── images/            # 7,349 .jpg
│   └── annotations/
│       ├── trimaps/       # Pixel-level trimaps (1=animal, 2=border, 3=bg)
│       └── trainval.txt   # Split list
├── model/
│   └── best_model.pth     # Best checkpoint (lowest val loss)
└── checkpoints/           # Local training checkpoints
```

## Approach

### Dataset
- **Source**: [Oxford-IIIT Pet](https://www.robots.ox.ac.uk/~vgg/data/pets/) (37 breeds, 7.3 k images)
- **Task simplification**: trimap → binary mask (`pixel == 1` → animal, else background)
- **Augmentation**: resize to 256×256, random horizontal flip, ImageNet
  normalization
- **Split**: 90 % train / 10 % validation, seeded for reproducibility

### Model — U-Net
A straightforward encoder–decoder with skip connections, implemented from
scratch in [src/model.py](src/model.py):

- 4 encoder stages: `[64, 128, 256, 512]` channels, each a `DoubleConv`
  (Conv → BN → ReLU ×2) followed by 2×2 max-pool
- Bottleneck: 1024 channels
- 4 decoder stages: `ConvTranspose2d` for up-sampling, concat with the
  matching encoder skip, then `DoubleConv`
- Final 1×1 conv → single-channel logit map

### Training
- **Loss**: `BCEWithLogitsLoss + Soft Dice Loss` — Dice stabilises learning
  on the class-imbalanced background
- **Optimizer**: Adam, `lr = 1e-4`
- **Scheduler**: `ReduceLROnPlateau` (patience 3, factor 0.5)
- **Batch size**: 16 on T4 / 8 locally
- **Epochs**: 20
- **Metrics tracked**: pixel accuracy and IoU (IoU is the more meaningful
  one — accuracy is inflated by the background class)

## How to run

### 1. Local (CPU / MPS)
Slow on CPU/MPS — useful for debugging, not full training. From the
**repo root**:

```bash
pip install torch torchvision tqdm pillow numpy
python src/train.py
```

Configuration (paths, batch size, epochs, seed) lives at the top of
[src/train.py](src/train.py). Paths are resolved relative to the script,
so the working directory does not matter.

### 2. Colab (recommended)
The [Colab notebook](notebooks/train_colab.ipynb) is fully self-contained
— it downloads the dataset, defines the model inline, and trains end-to-end:

1. Open `notebooks/train_colab.ipynb` in Colab
2. `Runtime → Change runtime type → T4 GPU`
3. `Runtime → Run all`

A full 20-epoch run takes ~12 minutes on T4 and produces the loss curves
and qualitative samples shown above.

## Sample predictions

The model handles clean, well-contrasted scenes near-perfectly. The harder
cases are:
- **Low contrast** (e.g. white dog against bright sky / road) — model
  over-predicts foreground
- **Occlusion / cluttered backgrounds** — model under-predicts, missing
  parts of the body

## Possible improvements
- **Stronger augmentation**: random crops, brightness/contrast jitter,
  affine transforms — should help the low-contrast failure mode
- **Pretrained encoder** (ResNet34 / EfficientNet via
  `segmentation_models_pytorch`) — typically pushes IoU to ~0.88+
- **Higher resolution** (384 or 512) — better boundary detail
- **Boundary-aware loss** (Tversky, Focal-Tversky, or a boundary loss
  term) — cleaner mask edges
- **Longer training** with cosine LR schedule — the loss curve has not
  plateaued at epoch 20

## License
Code: MIT. Dataset: see the [Oxford-IIIT Pet license](https://www.robots.ox.ac.uk/~vgg/data/pets/).
