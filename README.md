# Vision Transformer From Scratch (PyTorch)

A from-scratch PyTorch implementation of the Vision Transformer (ViT), based on *["An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"](https://arxiv.org/abs/2010.11929)*, trained end-to-end for plant leaf disease classification (39 classes).

The model is built without any pretrained backbones — patch embedding, the transformer encoder, and the classification head are all implemented manually and trained from random initialization.

## Overview

The notebook (`Vision_Transformer.ipynb`) walks through:

1. **Patch embedding** — splitting an input image into fixed-size patches via a strided convolution, prepending a learnable `[CLS]` token, and adding learnable position embeddings.
2. **Transformer encoder** — a stack of pre-norm encoder blocks, each with multi-head self-attention and a GELU MLP, connected with residuals.
3. **Classification head** — a linear layer on top of the final `[CLS]` token representation.
4. **Data pipeline** — loading and splitting an `ImageFolder`-style dataset, with augmentation (random crop, flips, rotation, color jitter, random erasing) for training and simple resize/normalize for testing.
5. **Training loop** — mixed-precision training with `AdamW`, a cosine annealing LR schedule, label smoothing, checkpointing of the best model, and progress tracking with `tqdm`.
6. **Inference/visualization** — a helper to run the trained model on a random (or specific) test image and display the prediction alongside the ground truth label and confidence.

## Model Architecture

| Component | Value |
|---|---|
| Input image size | 64 × 64 |
| Patch size | 8 × 8 (→ 64 patches + 1 `[CLS]` token = 65 tokens) |
| Embedding dimension | 384 |
| Attention heads | 6 |
| Encoder layers | 8 |
| MLP hidden dimension | 1536 |
| Dropout | 0.2 |
| Output classes | 39 |

The patch embedding is implemented with a single `Conv2d(kernel_size=8, stride=8)`, which is mathematically equivalent to splitting the image into non-overlapping patches and linearly projecting each one. Each encoder block follows the pre-LayerNorm design (`LN → MHSA → residual → LN → MLP → residual`), and `nn.MultiheadAttention` is used for the self-attention computation.

## Dataset

The notebook trains on a plant leaf disease dataset organized in `ImageFolder` format (one subdirectory per class, 39 classes total), split 80/20 into train and test sets with a fixed random seed. Training data is additionally expanded 4x via a wrapper dataset that adds horizontal-flip, vertical-flip, and both-flip variants of each image.

> **Note:** Update the `DATA_DIR` path in the notebook to point to your local copy of the dataset before running.

## Results

Trained for 50 epochs with `AdamW` (lr=1e-4, weight decay=0.03), cosine annealing schedule, label smoothing (0.1), and automatic mixed precision:

- **Final test accuracy: ~99.1%**
- **Final train accuracy: ~99.6%**

Checkpoints are saved automatically (`checkpoint.pth`) whenever test accuracy improves, and training can be resumed from the last checkpoint.

## Requirements

```
torch
torchvision
pandas
matplotlib
tqdm
```

A CUDA-capable GPU is recommended (the notebook uses `torch.amp` autocast/GradScaler and `torch.compile`, both of which target CUDA).

## Usage

1. Install the dependencies above.
2. Point `DATA_DIR` in the data-loading cell to your dataset directory.
3. Run the notebook top to bottom:
   - Cells 1–4 define the model (`Patches_to_Embedding`, `EncoderBlock`, `Encoder`, `ViT`).
   - Cells 5–13 build the data pipeline and loaders.
   - Cell 14 runs the training loop (resumable via `checkpoint.pth`).
   - Cells 16–18 run inference on random/specific test images with a plotted prediction.

## Project Structure

```
.
├── Vision_Transformer.ipynb   # Full implementation: model, data, training, inference
├── README.md
└── .gitignore
```

## Acknowledgements

Based on the architecture introduced in Dosovitskiy et al., *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale* (ICLR 2021).