import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """İki ardışık Conv2d → BatchNorm → ReLU bloğu. U-Net'in temel yapı taşı."""

    def __init__(self, in_channels, out_channels):
        """
        Args:
            in_channels  (int): Giriş kanal sayısı.
            out_channels (int): Çıkış kanal sayısı.
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        """
        Args:
            x (torch.Tensor): [B, in_channels, H, W]

        Returns:
            torch.Tensor: [B, out_channels, H, W]
        """
        return self.block(x)


class UNet(nn.Module):
    """
    Encoder-decoder mimarisi ile binary segmentasyon için basit U-Net.

    Encoder her adımda spatial boyutu yarıya indirir, kanal sayısını ikiye katlar.
    Decoder skip connection'lar ile encoder özelliklerini birleştirir.
    """

    def __init__(self, in_channels=3, out_channels=1, features=[64, 128, 256, 512]):
        """
        Args:
            in_channels  (int): Giriş görüntüsünün kanal sayısı (RGB → 3).
            out_channels (int): Çıkış kanal sayısı (binary mask → 1).
            features     (list[int]): Her encoder katmanındaki kanal sayıları.
        """
        super().__init__()

        self.encoders = nn.ModuleList()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder: her adımda kanal sayısı ikiye katlanır
        prev = in_channels
        for f in features:
            self.encoders.append(DoubleConv(prev, f))
            prev = f

        # Bottleneck
        self.bottleneck = DoubleConv(features[-1], features[-1] * 2)

        self.decoders = nn.ModuleList()
        self.upconvs  = nn.ModuleList()

        # Decoder: her adımda ConvTranspose2d ile boyut ikiye katlanır
        for f in reversed(features):
            self.upconvs.append(nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2))
            self.decoders.append(DoubleConv(f * 2, f))

        # Final 1x1 conv
        self.final_conv = nn.Conv2d(features[0], out_channels, kernel_size=1)

    def forward(self, x):
        """
        Encoder → bottleneck → decoder akışını çalıştırır.

        Args:
            x (torch.Tensor): [B, in_channels, H, W]

        Returns:
            torch.Tensor: [B, out_channels, H, W], sigmoid uygulanmamış logit.
        """
        skip_connections = []

        # Encoder
        for encoder in self.encoders:
            x = encoder(x)
            skip_connections.append(x)
            x = self.pool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Decoder
        skip_connections = skip_connections[::-1]
        for i, (upconv, decoder) in enumerate(zip(self.upconvs, self.decoders)):
            x = upconv(x)
            x = torch.cat([skip_connections[i], x], dim=1)
            x = decoder(x)

        return self.final_conv(x)


if __name__ == "__main__":
    model = UNet(in_channels=3, out_channels=1)
    x = torch.randn(2, 3, 256, 256)
    out = model(x)
    print("Output shape:", out.shape)  # [2, 1, 256, 256] bekliyoruz
