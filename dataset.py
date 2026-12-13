from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from config import *

normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
train_transform = transforms.Compose(
    [
        transforms.Resize((256, 256)),
        transforms.RandomCrop(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        normalize,
    ]
)
eval_transform = transforms.Compose(
    [
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        normalize,
    ]
)


def get_loader(path, training=False):
    dataset = datasets.ImageFolder(
        path, transform=train_transform if training else eval_transform
    )
    if dataset.classes != CLASS_NAMES:
        raise ValueError(
            f"Unexpected classes in {path}: {dataset.classes}; expected {CLASS_NAMES}"
        )
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=training,
        num_workers=NUM_WORKERS,
        pin_memory=PIN_MEMORY,
    )
