# Flower 102 Classifier

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-TorchScript-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Model-EfficientNet--B0-blue)
![License](https://img.shields.io/badge/License-MIT-green)

A fast, CPU-friendly image classifier that recognizes **102 flower species** from a single photo. The final model, EfficientNet-B0 fine-tuned with `timm`, reaches **98.4% top-1 accuracy** on a held-out test set. It runs in about **23 ms per image on a laptop CPU** and ships as one self-contained **17 MB TorchScript file**.

The project was built for a university competition that scored teams on accuracy (60%), CPU inference speed (25%) and model size (15%). The work therefore focused on the trade-off between accuracy and efficiency, and on keeping the evaluation free of data leakage.

## Highlights

- **Leakage-controlled dataset.** We checked labels against the original Oxford source and found duplicates and near-duplicates with perceptual hashing and feature similarity. We then removed images that overlapped the test split. That left 7,339 clean development images, split into three frozen cross-validation folds.
- **Systematic model selection.** We compared ConvNeXtV2-Tiny (a high-accuracy teacher), EfficientNet-B0 and MobileNetV4-Small, and also tried knowledge distillation and learning-rate tuning. Each candidate was scored on accuracy, latency and file size together.
- **Pre-registered decision.** The final model and its training recipe were [recorded and frozen](docs/FINAL_MODEL_DECISION.md) before the test set was opened.
- **One-file deployment.** Normalization, the network and softmax are packed into a single TorchScript graph. No Python source or separate weight file is needed at inference time.

## Results

| Metric | Value |
|---|---:|
| Test accuracy: 819 held-out images, never used in training | **806 / 819 = 98.41%** |
| 3-fold cross-validation accuracy: 7,339 images | **7,226 / 7,339 = 98.46%** |
| Model file size (`model.pt`) | **17.2 MB** |
| CPU latency: forward pass only, batch size 1 | **23.1 ms / image** |
| CPU latency: image read + preprocessing + prediction | **33.4 ms / image** |

Latencies were measured on our laptop CPU with 50 warm-up runs and 5 × 1,000 predictions. Full numbers are in the [experiment report](docs/EXPERIMENT_REPORT.md).

### Model comparison (3-fold cross-validation)

| Model | Top-1 accuracy | FP16 weight size | CPU latency |
|---|---:|---:|---:|
| **EfficientNet-B0 (selected)** | **98.46%** | 8.5 MB | 30.2 ms |
| MobileNetV4 Conv Small | 97.89% | 5.4 MB | 18.1 ms |
| ConvNeXtV2-Tiny (teacher, fold 0 only) | 99.68% | 56.0 MB | 90.9 ms* |

\* Teacher latency was measured in FP32 with a shorter benchmark (10 warm-ups + 100 images). The other two rows use FP16 weights and 50 warm-ups + 5 × 1,000 images. All latencies include reading the image from disk.

ConvNeXtV2 was the most accurate model, but it was too large and too slow for the competition's targets. EfficientNet-B0 was chosen over MobileNetV4 because it got 42 more images right while still staying well within the latency budget.

## Quick start

```bash
git clone https://github.com/nisattm/flower-102-classifier.git
cd flower-102-classifier
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r submission/requirements.txt
python src/predict_torchscript.py --image path/to/flower.jpg
```

The script prints the predicted `class_id` (1–102), `class_name` and `confidence`.

To use the model directly from Python:

```python
import torch

model = torch.jit.load("submission_ready/model.pt", map_location="cpu").eval()
probs = model(torch.rand(1, 3, 224, 224))   # RGB, values in [0, 1]
print(probs.shape)                          # torch.Size([1, 102])
```

The input must be an RGB image resized to a 256-pixel short side, center-cropped to 224 × 224 and scaled to `[0, 1]`. Do **not** normalize it yourself, because mean/std normalization is built into the model. Output column `i` is class `i + 1`.

## Training recipe

- Backbone: `efficientnet_b0.ra4_e3600_r224_in1k` (ImageNet-pretrained, via `timm`)
- Input size 224 × 224, seed 42, AdamW (weight decay 0.05), label smoothing 0.1
- 3 head-only warm-up epochs, then full fine-tuning (backbone LR 1e-4, head LR 1e-3, cosine decay)
- 14 epochs on all 7,339 development images, batch size 8 with an effective batch size of 32

```bash
python src/train_final.py --data path/to/flower_data --run artifacts/runs/efficient_final_all_dev \
  --model efficient --batch 8 --workers 2 --epochs 14 --backbone-lr 0.0001
python src/export_torchscript_submission.py --source submission/model.pth --output submission_ready/model.pt
```

Run all commands from the repository root. The image dataset, pretrained-weight cache and intermediate checkpoints are not stored in Git.

## Repository structure

```
flower-102-classifier/
├── src/                 Python scripts: data audit, training, evaluation, export, prediction
├── scripts/             PowerShell pipelines used for the training and benchmark runs
├── notebooks/           Google Colab notebooks for GPU training
├── docs/                Experiment report, model decision, CPU target notes, project plan
├── artifacts/           Data audit results, frozen folds, benchmark JSON files
├── submission_ready/    Final one-file TorchScript model (model.pt)
├── submission/          Earlier Python inference package, kept for reproducibility
├── class_names.json     Class ID → flower name mapping
└── requirements.txt
```

Main scripts in `src/`:

| Script | Purpose |
|---|---|
| `audit_data.py`, `find_phash.py`, `find_near.py`, `find_features.py`, `verify_*.py` | Dataset audit: duplicates, near-duplicates and label checks |
| `train.py`, `train_final.py`, `distill.py` | Cross-validation training, final training, distillation |
| `evaluate_checkpoint.py`, `evaluate_torchscript_*.py`, `benchmark*.py` | Accuracy and latency measurement |
| `export_model.py`, `export_torchscript_submission.py` | Export to FP16 weights and to TorchScript |
| `predict.py`, `predict_torchscript.py` | Single-image prediction |
| `make_report.py` | Regenerates `docs/EXPERIMENT_REPORT.md` from the recorded runs |

## Team

| Name | GitHub |
|---|---|
| Nisa Atım | [@nisattm](https://github.com/nisattm) |
| Ceren Yüksel | |
| Mustafa Eymen Aslan | |
| Efekan Coşkun | |

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details. The Oxford Flowers 102 dataset is subject to its own terms.
