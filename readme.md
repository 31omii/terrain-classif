# Machine Vision System for Terrain Classification

A deep learning-based computer vision system for classifying terrain images using transfer learning. The project compares MobileNetV3-Large and ResNet18 and uses Gradient-weighted Class Activation Mapping (Grad-CAM) to visualize image regions that influence predictions. It is intended as a foundation for terrain perception in autonomous mobile robots.

## Features

- Four-class terrain classification: grass, marshy, rocky and sandy.
- ImageNet-pretrained CNNs with full-network fine-tuning.
- Data augmentation, adaptive learning rate scheduling and early stopping.
- Model evaluation using accuracy, weighted precision, recall and F1-score.
- Batch inference on unseen images with softmax confidence and inference latency.
- Grad-CAM heatmaps and overlays saved as 300 DPI figures.
- Automatic CUDA, Apple MPS or CPU device selection.

## Project structure

```text
terrain/
├── README.md
├── config.py              # Paths and hyperparameters
├── dataset.py             # Transforms and data loaders
├── model.py               # CNN architectures
├── train.py               # Training and validation
├── test.py                # Evaluation and plots
├── deploy.py              # Inference and Grad-CAM
├── requirements.txt
├── dataset/
│   ├── train/
│   ├── val/
│   └── test/
├── outputs/
│   ├── MobileNetV3/
│   ├── ResNet18/
│   └── test_results.csv
├── deploy/                # Unseen input images
└── deploy_results/        # Prediction visualizations
```

## Installation

Python 3.10 is recommended. From the project directory, create and activate a virtual environment (Windows PowerShell):

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If an existing environment already has a working CUDA-enabled PyTorch installation, reuse it. For GPU-specific installation instructions, see [PyTorch](https://pytorch.org/get-started/locally/). An internet connection may be required to download pretrained weights during initial training.

## Dataset preparation

Place images in the following four class folders inside **each** of `dataset/train/`, `dataset/val/` and `dataset/test/` with 80% 10% 10% split:

```text
dataset/train/
├── Grass Terrain/
├── Marshy Terrain/
├── Rocky Terrain/
└── Sandy Terrain/
```

Keep the folder names identical across splits and avoid duplicate images across training, validation and testing sets. The dataset loader validates the alphabetical class mapping. Images are normalized using ImageNet statistics; training also applies random crops, flips, rotations and color jitter. Validation, testing and deployment use a deterministic 224 × 224 resize.

## Training configuration

| Parameter | Value |
|---|---|
| Architectures | MobileNetV3-Large, ResNet18 |
| Input size | 224 × 224 |
| Batch size | 32 |
| Maximum epochs | 50 |
| Optimizer | AdamW |
| Learning rate | 1e-4 |
| Weight decay | 1e-4 |
| Loss | CrossEntropyLoss |
| Scheduler | ReduceLROnPlateau (validation loss) |
| LR factor / patience | 0.1 / 3 epochs |
| Minimum LR | 1e-6 |
| Early stopping patience | 10 epochs |
| Random seed | 42 |

Settings can be modified in `config.py`.

## Usage

### 1. Train

```bash
python train.py
```

Both models are fine-tuned sequentially. The checkpoint with the highest validation accuracy is saved for each model, together with training history and loss/accuracy curves.

### 2. Evaluate

```bash
python test.py
```

The script loads the best checkpoints and evaluates both models on the held-out test split. It saves weighted classification metrics, row-normalized confusion matrices and per-class accuracy plots.

### 3. Deploy

Place unseen images directly inside `deploy/`, then run:

```bash
python deploy.py
```

Select `1` for MobileNetV3-Large or `2` for ResNet18. Model names are also accepted. The selected model is loaded once and processes all supported images in the folder (JPG, JPEG, PNG, BMP, TIFF and WebP).

Each result contains the original image, Grad-CAM heatmap, overlay, predicted terrain, confidence, inference time and model name. Results are saved in `deploy_results/` with model-specific filenames.

## Model performance

Previously recorded test results:

| Model | Test accuracy |
|---|---:|
| MobileNetV3-Large | 93.58% |
| ResNet18 | 97.43% |

These are historical results, not a new benchmark of the consolidated code. Run `test.py` to reproduce or update the metrics with your dataset and checkpoints. The small test set limits conclusions about generalization.


## Technologies

Python, PyTorch, Torchvision, OpenCV, NumPy, Pandas, Matplotlib, scikit-learn, Pillow and pytorch-grad-cam.

## Future scope

- Integration with a robotic camera or ROS-based perception pipeline.
- Evaluation on larger and more diverse terrain datasets.
- Model optimization for embedded and edge devices.
- Confidence calibration and unknown-terrain detection.

The current implementation is an offline image classification system; live robotic integration is future work. Dataset images and trained checkpoints must be supplied separately. End-to-end verification of the consolidated implementation remains pending.
