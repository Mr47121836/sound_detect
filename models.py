import torch
import torch.nn as nn
import torch.nn.functional as F

class AnomalyAutoencoder(nn.Module):
    def __init__(self, n_mels: int = 128, latent_dim: int = 128):
        super().__init__()
        self.n_mels = n_mels
        self.latent_dim = latent_dim

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 3, stride=2, padding=1), nn.BatchNorm2d(512), nn.LeakyReLU(0.2),
        )

        self.pool = nn.AdaptiveAvgPool2d((8, 16))
        self.flatten = nn.Flatten()

        # VAE Latent
        self.fc_mu = nn.Linear(512 * 8 * 16, latent_dim)
        self.fc_logvar = nn.Linear(512 * 8 * 16, latent_dim)

        self.fc_decode = nn.Linear(latent_dim, 512 * 8 * 16)

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(256), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(256, 128, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(128), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64), nn.LeakyReLU(0.2),
            nn.ConvTranspose2d(64, 1, 3, stride=2, padding=1, output_padding=1),
        )

        # 用于 Feature Loss 的中间特征层（我们取 Encoder 的 3 个特征）
        self.feature_layers = nn.ModuleList([
            nn.Conv2d(1, 64, 3, stride=2, padding=1),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
        ])

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, return_features=False):
        # 主路径
        enc = self.encoder(x)
        pooled = self.pool(enc)
        flat = self.flatten(pooled)

        mu = self.fc_mu(flat)
        logvar = self.fc_logvar(flat)
        z = self.reparameterize(mu, logvar)

        z_dec = self.fc_decode(z).view(-1, 512, 8, 16)
        recon = self.decoder(z_dec)

        if recon.shape[-2:] != x.shape[-2:]:
            recon = F.interpolate(recon, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)

        if return_features:
            # 计算中间特征用于 Feature Loss
            feats = []
            out = x
            for layer in self.feature_layers:
                out = layer(out)
                feats.append(out)
            return recon, mu, logvar, feats

        return recon, mu, logvar

# ====================== 可选：更轻量的版本（适合显存较小的情况） ======================
class LightAnomalyAutoencoder(nn.Module):
    """更轻量版本，适合快速实验或边缘设备部署"""
    def __init__(self, n_mels=128, latent_dim=64):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        
        self.pool = nn.AdaptiveAvgPool2d((4, 8))
        self.bottleneck = nn.Linear(128*4*8, latent_dim)
        self.unbottleneck = nn.Linear(latent_dim, 128*4*8)
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, 1, 3, stride=2, padding=1, output_padding=1),
        )

    def forward(self, x):
        enc = self.encoder(x)
        pooled = self.pool(enc)
        flat = pooled.view(pooled.size(0), -1)
        latent = self.bottleneck(flat)
        unflat = self.unbottleneck(latent).view(-1, 128, 4, 8)
        dec = self.decoder(unflat)
        dec = F.interpolate(dec, size=(x.shape[2], x.shape[3]), mode='bilinear', align_corners=False)
        return dec


# ====================== 测试代码 ======================
if __name__ == "__main__":
    model = AnomalyAutoencoder(n_mels=128, latent_dim=128)
    dummy_input = torch.randn(8, 1, 128, 313)   # 典型 MIMII 10秒音频 (16kHz, hop=512)
    output = model(dummy_input)
    print(f"Input shape : {dummy_input.shape}")
    print(f"Output shape: {output.shape}")
    print("模型参数量:", sum(p.numel() for p in model.parameters()) / 1e6, "M")