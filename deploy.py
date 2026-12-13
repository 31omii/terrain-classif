import time
import cv2
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
import torch
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from config import *
from dataset import eval_transform
from model import get_model


def load_model(name):
    checkpoint = torch.load(
        OUTPUT_DIR / name / BEST_MODEL_NAME, map_location=DEVICE, weights_only=True
    )
    if (
        checkpoint.get("class_names", CLASS_NAMES) != CLASS_NAMES
        or checkpoint["model_name"] != name
    ):
        raise ValueError("Checkpoint metadata mismatch")
    model = get_model(name, pretrained=False).to(DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval()


def get_target_layer(name, model):
    return model.layer4[-1] if name == "ResNet18" else model.features[-1]


def synchronize():
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elif DEVICE == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def predict(model, image):
    tensor = eval_transform(image).unsqueeze(0).to(DEVICE)
    synchronize()
    start = time.perf_counter()
    output = model(tensor)
    synchronize()
    elapsed = (time.perf_counter() - start) * 1000
    confidence, prediction = output.softmax(1).max(1)
    return tensor, prediction.item(), confidence.item(), elapsed


def generate_gradcam(model, target_layer, tensor, image, prediction):
    with GradCAM(model=model, target_layers=[target_layer]) as cam:
        grayscale = cam(
            input_tensor=tensor, targets=[ClassifierOutputTarget(prediction)]
        )[0]
    grayscale = cv2.resize(grayscale, image.size)
    rgb = np.asarray(image, dtype=np.float32) / 255.0
    heatmap = cv2.cvtColor(
        cv2.applyColorMap(np.uint8(255 * grayscale), cv2.COLORMAP_TURBO),
        cv2.COLOR_BGR2RGB,
    )
    overlay = show_cam_on_image(
        rgb, grayscale, use_rgb=True, colormap=cv2.COLORMAP_TURBO
    )
    return heatmap, overlay


def save_result(path, image, heatmap, overlay, prediction, confidence, elapsed, name):
    fig, axes = plt.subplots(1, 4, figsize=(18, 6))
    for ax, data, title in zip(
        axes[:3], [image, heatmap, overlay], ["Original", "Grad-CAM Heatmap", "Overlay"]
    ):
        ax.imshow(data)
        ax.set_title(title)
        ax.axis("off")
    ax = axes[3]
    ax.axis("off")
    ax.text(
        0,
        0.95,
        "Terrain Classification",
        fontsize=17,
        color="green",
        weight="bold",
        transform=ax.transAxes,
    )
    for y, text in [
        (0.78, f"Prediction:\n{CLASS_NAMES[prediction]}"),
        (0.58, f"Confidence:\n{confidence:.2%}"),
        (0.38, f"Inference:\n{elapsed:.2f} ms"),
        (0.18, f"Model:\n{name}"),
    ]:
        ax.text(0, y, text, fontsize=15, va="top", transform=ax.transAxes)
    fig.tight_layout()
    output = DEPLOY_OUTPUT_DIR / f"{path.name}_{name}_result.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {output}")


def process_image(path, name, model, target_layer):
    with Image.open(path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
    tensor, prediction, confidence, elapsed = predict(model, image)
    print(
        f"\n{path.name}\nPrediction: {CLASS_NAMES[prediction]}\nConfidence: {confidence:.2%}\nInference: {elapsed:.2f} ms"
    )
    heatmap, overlay = generate_gradcam(model, target_layer, tensor, image, prediction)
    save_result(path, image, heatmap, overlay, prediction, confidence, elapsed, name)


def main():
    print("Terrain Deployment\n1. MobileNetV3\n2. ResNet18")
    mapping = {
        "1": "MobileNetV3",
        "mobilenetv3": "MobileNetV3",
        "mobilenet": "MobileNetV3",
        "2": "ResNet18",
        "resnet18": "ResNet18",
        "resnet": "ResNet18",
    }
    name = mapping.get(input("Select Model: ").strip().lower())
    if name is None:
        print("Invalid selection.")
        return
    images = sorted(
        p
        for p in DEPLOY_DIR.iterdir()
        if p.is_file()
        and p.suffix.lower()
        in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    )
    if not images:
        print(f"No images found in {DEPLOY_DIR}")
        return
    model = load_model(name)
    target_layer = get_target_layer(name, model)
    for path in images:
        process_image(path, name, model, target_layer)


if __name__ == "__main__":
    main()
