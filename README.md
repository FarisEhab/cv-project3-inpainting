# Project 3 — Image Inpainting (Computer Vision)

This project implements a **neural network–based image inpainting** pipeline using:
- a **Reconstructor (encoder–decoder)** with attention-style gates,
- a **Discriminator (PatchGAN-like)** for adversarial learning,
- **Perceptual loss** using pretrained VGG features,
- and synthetic **random masks** to simulate missing/corrupted regions.

The goal is to reconstruct masked regions while preserving overall structure and texture.

---

## 1) Requirements

### Software
- Python 3.10+ (3.9+ should work)
- PyTorch + torchvision
- NumPy, OpenCV, Pillow
- scikit-image (for SSIM / PSNR)

> Optional (depending on your environment): tqdm, matplotlib

### Hardware
- GPU recommended (CUDA)
- CPU works but training will be slow

---

## 2) Project structure

You only need:
- `Faris_Project2.ipynb` (the notebook)
- A dataset folder with images (see below)

No extra scripts are required.

---

## 3) Dataset

### Dataset rules (assignment):
- Visual dataset
- ≥ 1000 images (not MNIST)
- Image size ≥ 200×200

In the notebook, set:
- `root_dir = "PATH_TO_IMAGENET_FOLDER"` (or any dataset root)

Images are resized to **256×256** during training.

---

## 4) How to run

1) Open the notebook:
- Jupyter Notebook / JupyterLab / VS Code

2) Edit dataset path:
- Find the cell that defines `root_dir` and set it to your dataset location.

3) Run all cells top-to-bottom.

The notebook will:
- load images,
- generate random masks,
- train reconstructor + discriminator,
- compute PSNR and SSIM,
- and visualize inpainting outputs.

---

## 5) Main method (overview)

**Input:** image `I`  
**Mask:** binary mask `M`  
**Masked image:** `I_masked = I ⊙ (1 − M)`

**Model components**
- `Reconstructor`: predicts `I_hat` from `I_masked`
- `Discriminator`: classifies real vs generated images (patch-level)

**Losses**
- Reconstruction loss: L1 / MAE
- Perceptual loss: VGG feature distance
- Adversarial loss: GAN objective (BCE-with-logits)

---

## 6) Metrics

Implemented metrics:
- **PSNR**
- **SSIM**

> Note: for full rubric compliance you should evaluate metrics on a held-out validation/test set (train/val/test split).

---

## 7) Notes for rubric compliance (to-do checklist)

Your current notebook already covers:
- NN-based solution (reconstructor + discriminator)
- valid dataset size and image resolution
- PSNR + SSIM metrics
- reasonable inpainting losses (L1 + perceptual + adversarial)

To fully match the rubric, ensure you also add:
- **Train/Val/Test split**
- **At least 3 training-dynamics metrics** (excluding loss), e.g.:
  - PSNR, SSIM, discriminator accuracy (or generator fool rate),
  - gradient norm, learning rate, or validation reconstruction error
- **Git repository + README** (this file)
- Full report with:
  - dataset examples,
  - architecture diagram,
  - training curves,
  - hyperparameter justification,
  - runtime environment,
  - bibliography / inspiration sources.

---

## 8) Reproducibility

For reproducible results:
- Set random seeds (PyTorch/NumPy)
- Fix dataset sample count (e.g., `max_samples=12000`)
- Keep the same image resize size and mask generator settings

---

## 9) Author

Faris Abdelsalam
