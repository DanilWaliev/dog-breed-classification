import torch.nn as nn
from torchvision import models

NUM_CLASSES = 120


def build_model(pretrained: bool):
    if pretrained:
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1)
    else:
        model = models.convnext_tiny(weights=None)

    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, NUM_CLASSES)
    return model


if __name__ == "__main__":
    import torch

    model = build_model(pretrained=True)
    print("последний слой:", model.classifier[-1])
    n_params = sum(p.numel() for p in model.parameters())
    print(f"параметров: {n_params / 1e6:.1f} млн")

    x = torch.randn(4, 3, 224, 224)
    print("выход сети:", model(x).shape)