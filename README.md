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

### What this notebook expects:
A folder containing images in any nested structure, e.g.:
