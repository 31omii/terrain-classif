from torch import nn
from torchvision.models import (
    mobilenet_v3_large,
    MobileNet_V3_Large_Weights,
    resnet18,
    ResNet18_Weights,
)
from config import NUM_CLASSES


def get_model(model_name: str, pretrained: bool = True) -> nn.Module:
    if model_name == "MobileNetV3":
        model = mobilenet_v3_large(
            weights=MobileNet_V3_Large_Weights.DEFAULT if pretrained else None
        )
        model.classifier[-1] = nn.Linear(model.classifier[-1].in_features, NUM_CLASSES)
    elif model_name == "ResNet18":
        model = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    return model
