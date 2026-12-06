"""
encoder.py: formation encoder f_theta. Image (B, 3, H, W) -> N target points (B, N, 3).

ResNet-50 backbone, then a fully connected head. Output goes through tanh, so
points live in [-1, 1]^3. Scale to metres (5 m / 25 m range) after the model.
"""
import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights


class FormationEncoder(nn.Module):
    def __init__(self, n_points=100, pretrained=True, hidden=1024):
        super().__init__()
        self.n = n_points
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.fc = nn.Identity()                  # keep the 2048-d feature vector
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(2048, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_points * 3), nn.Tanh(),
        )

    def forward(self, x):
        return self.head(self.backbone(x)).view(-1, self.n, 3)