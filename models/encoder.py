import torch.nn as nn
from torchvision.models import resnet50, ResNet50_Weights

#Now we will create our own neural network model named FormationEncoder which takes batch of input images and produced 3D target points.
class FormationEncoder(nn.Module):
    def __init__(self, n_points=100, pretrained=True, hidden=1024):
        super().__init__()
        self.n = n_points
        weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        backbone = resnet50(weights=weights)
        backbone.fc = nn.Identity() #so that we can use the features from the last layer before the classifier
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(2048, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden), nn.ReLU(inplace=True),
            nn.Linear(hidden, n_points * 3), nn.Tanh(),
        ) #This is our own defined neural network head which takes features from backbone and converts them into the desired output shape. The output shape is (n_points * 3) because we want to predict n_points in 3D space (x, y, z coordinates).

    def forward(self, x):
        return self.head(self.backbone(x)).view(-1, self.n, 3) # 1st backbone extracts the features then head predicts the 3D coordinates of n_points. Then .view() reshapes it withoutout copying. -1 means automatically infer the it's value. 