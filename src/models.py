import torch.nn as nn
import torch.nn.functional as F
import torchvision


def conv_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """3 conv blocks: 64x64 -> 32 -> 16 -> 8, then global average pool + linear."""
    def __init__(self, n_classes=10, p_drop=0.3):
        super().__init__()
        self.features = nn.Sequential(conv_block(3, 32), conv_block(32, 64), conv_block(64, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(p_drop), nn.Linear(128, n_classes))

    def forward(self, x):
        return self.head(self.features(x))


class FineTuneResNet18(nn.Module):
    """ImageNet-pretrained ResNet-18, all weights trainable, new 10-class head."""
    def __init__(self, n_classes=10, size=128):
        super().__init__()
        self.size = size
        self.net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
        self.net.fc = nn.Linear(self.net.fc.in_features, n_classes)

    def forward(self, x):
        x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False)
        return self.net(x)