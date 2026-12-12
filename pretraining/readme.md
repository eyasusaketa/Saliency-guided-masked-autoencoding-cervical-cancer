# Saliency-Guided Masked Autoencoding (SG-MAE) Pretraining

Self-supervised vision pretraining script in PyTorch built around a **ViT-Tiny** (`vit_tiny_patch16_224`) encoder and a lightweight Transformer decoder using pixel- and patch-embedding-variance saliency fusion to guide patch masking.

## Method Overview

For each batch of size 224 x 224 x 3 partitioned into N = 196 non-overlapping 16 x 16 patches:

1. **Patch and Embedding Saliency:**
   - Computes per-patch pixel variance across the 16 x 16 x 3 = 768 patch elements and patch-embedding variance across embedding dimensions of `patch_embed(batch_x)`.
   - Applies per-sample min-max normalization into [0, 1] (`minmax_normalize`) with numerical stability clamping (`eps=1e-8`).
   - Fuses both normalized scores with weight `ALPHA = 0.50` (`alpha * s_pix_norm + (1 - alpha) * s_emb_norm`).

2. **Saliency-Guided Masking:**
   - Given masking ratio `R_MASK = 0.75` and saliency-guided share `RHO = 0.70`:
     - `M_tot = floor(R_MASK * N)`
     - `M_sal = floor(RHO * M_tot)`
     - `M_rnd = M_tot - M_sal`
   - Selects the top `M_sal` highest-saliency patches, randomly samples `M_rnd` patches from the remaining unselected patches to form the masked set, and keeps the remaining `N - M_tot` patches as visible tokens.

3. **Encoder, Decoder, and Reconstruction Loss:**
   - Encodes visible tokens with positional embeddings using `vit_tiny_patch16_224`.
   - Restores token order with learnable `mask_token` embeddings and decodes with a 4-layer, 192-dim, 3-head Transformer decoder.
   - Optimizes the sum of squared patch reconstruction errors over masked patches (`compute_mae_loss`).

## Key Configuration Defaults

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `DATASET_PATH` | `/Users/mac/Desktop/ASTU/Datasets/Pretraining/pretraining_set` | Root directory of pretraining images |
| `OUTPUT_DIR` | `./sg_mae_pretraining` | Directory for checkpoints, stats, configs, and grids |
| `ENCODER_NAME` | `vit_tiny_patch16_224` | Backbone encoder from `timm` (`pretrained=False`) |
| `IMAGE_SIZE` / `PATCH_SIZE` | `224` / `16` | Input spatial size and non-overlapping patch size (N = 196) |
| `R_MASK` | `0.75` | Fraction of patches masked per image |
| `RHO` | `0.70` | Fraction of masked patches chosen by highest saliency (`RHO_VALUES` listed for ablations) |
| `ALPHA` | `0.50` | Fusion weight between normalized pixel variance and embedding variance |
| `DECODER_EMBED_DIM` / `DEPTH` / `HEADS` | `192` / `4` / `3` | Decoder hidden width, Transformer block count, and attention heads |
| `BATCH_SIZE` / `EPOCHS` | `32` / `300` | Mini-batch size and total pretraining epochs |
| `LEARNING_RATE` / `MIN_LR` | `1.5e-4` / `1e-6` | Peak and minimum learning rates with linear warmup (`WARMUP_EPOCHS=10`) + cosine decay |
| `GRAD_CLIP_NORM` | `1.0` | Global gradient norm clipping threshold |
| `NUM_WORKERS` | `0` on `mps`, else `4` | Avoids macOS `spawn` pickling overhead on Apple Silicon MPS |

## Running and Resuming Pretraining

Run directly as a script from the terminal:

