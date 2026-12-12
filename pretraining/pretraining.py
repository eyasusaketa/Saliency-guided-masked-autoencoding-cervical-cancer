import os
import json
import math
import random
import numpy as np
from PIL import Image
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from torchvision.utils import save_image

import timm
from timm.models.vision_transformer import Block


# ================================================================
# 1. CONFIGURATION 
# ================================================================

SEED = 42

DATASET_PATH = "/Users/mac/Desktop/ASTU/Datasets/Pretraining/pretraining_set"
OUTPUT_DIR = "./sg_mae_pretraining"

IMAGE_SIZE = 224
PATCH_SIZE = 16
CHANNELS = 3

# ViT-Tiny encoder 
ENCODER_NAME = "vit_tiny_patch16_224"

# r_mask: masking ratio
R_MASK = 0.75

# Saliency-guided masking ratio ablation: 10%, 30%,70% and 100%
RHO_VALUES = [0.10, 0.30, 0.70, 1.00]

# Default setting
RHO = 0.70

# alpha in [0, 1]: S_i^(b) = alpha * S_tilde_pix,i^(b) + (1 - alpha) * S_tilde_emb,i^(b)
ALPHA = 0.50

# Decoder (D)
DECODER_EMBED_DIM = 192
DECODER_DEPTH = 4
DECODER_NUM_HEADS = 3

# Training
BATCH_SIZE = 32
EPOCHS = 300
WARMUP_EPOCHS = 10
LEARNING_RATE = 1.5e-4
MIN_LR = 1e-6
WEIGHT_DECAY = 0.05
GRAD_CLIP_NORM = 1.0
NUM_WORKERS = 0 if torch.backends.mps.is_available() else 4


STATS_FILE = os.path.join(
    OUTPUT_DIR, "pretraining_dataset_statistics.json"
)
RECOMPUTE_STATS = False


CHECKPOINT_PATH = os.path.join(
    OUTPUT_DIR, "checkpoint_latest.pth"
)
RESUME = False
SAVE_RECONSTRUCTION_EVERY = 100

if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")


# ================================================================
# 2. REPRODUCIBILITY & FILE DISCOVERY
# ================================================================

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


IMAGE_EXTENSIONS = (
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
)


def collect_image_paths(root):
    paths = []
    for directory, _, filenames in os.walk(root):
        for filename in filenames:
            if filename.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(directory, filename))
    return sorted(paths)


# ================================================================
# 3. DATASET STATISTICS & PRETRAINING DATASET
# ================================================================

class StatisticsDataset(Dataset):
    def __init__(self, image_paths):
        self.image_paths = image_paths
        self.transform = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image = Image.open(self.image_paths[index]).convert("RGB")
        return self.transform(image)


def calculate_dataset_statistics(image_paths):
    dataset = StatisticsDataset(image_paths)
    loader_workers = 0 if DEVICE.type == "mps" else NUM_WORKERS
    loader = DataLoader(
        dataset,
        batch_size=128,
        shuffle=False,
        num_workers=loader_workers,
        pin_memory=(DEVICE.type == "cuda")
    )

    channel_sum = torch.zeros(3, dtype=torch.float64)
    channel_squared_sum = torch.zeros(3, dtype=torch.float64)
    total_pixels = 0

    print("\nCalculating pretraining dataset statistics...")
    for images in tqdm(loader):
        images = images.double()
        channel_sum += images.sum(dim=(0, 2, 3))
        channel_squared_sum += (images ** 2).sum(dim=(0, 2, 3))
        total_pixels += images.shape[0] * images.shape[2] * images.shape[3]

    mean_tensor = channel_sum / total_pixels
    var_tensor = (channel_squared_sum / total_pixels) - mean_tensor ** 2
    std_tensor = torch.sqrt(var_tensor.clamp(min=1e-12))

    mean = mean_tensor.tolist()
    std = std_tensor.tolist()

    statistics = {
        "mean": mean,
        "std": std,
        "number_of_images": len(image_paths)
    }

    with open(STATS_FILE, "w") as file:
        json.dump(statistics, file, indent=4)

    print("\nDataset mean:", mean)
    print("Dataset std:", std)
    return mean, std


def load_dataset_statistics(image_paths):
    if os.path.exists(STATS_FILE) and not RECOMPUTE_STATS:
        with open(STATS_FILE, "r") as file:
            statistics = json.load(file)
        print("\nLoaded saved dataset statistics.")
        return statistics["mean"], statistics["std"]
    return calculate_dataset_statistics(image_paths)


class PretrainingDataset(Dataset):
    def __init__(self, image_paths, mean, std, image_size=224):
        self.image_paths = image_paths
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

        self.augmentation = transforms.Compose([
            transforms.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")
        raw_image = self.augmentation(image)
        normalized_image = (raw_image - self.mean) / self.std
        return normalized_image, raw_image


# ================================================================
# 4. PATCH OPERATIONS & MIN-MAX NORMALIZATION
# ================================================================

def patchify(images, patch_size=16, channels=3):
    """Partition images [B, C, H, W] into N non-overlapping patches [B, N, P*P*C]."""
    B, C, H, W = images.shape
    assert H == W and H % patch_size == 0
    h = H // patch_size
    w = W // patch_size

    patches = images.reshape(B, C, h, patch_size, w, patch_size)
    patches = patches.permute(0, 2, 4, 3, 5, 1)
    patches = patches.reshape(B, h * w, patch_size * patch_size * channels)
    return patches


def unpatchify(patches, patch_size=16, channels=3):
    """Assemble patches [B, N, P*P*C] back into images [B, C, H, W]."""
    B, N, _ = patches.shape
    h = w = int(math.sqrt(N))
    assert h * w == N

    images = patches.reshape(B, h, w, patch_size, patch_size, channels)
    images = images.permute(0, 5, 1, 3, 2, 4)
    images = images.reshape(B, channels, h * patch_size, w * patch_size)
    return images


def minmax_normalize(scores, eps=1e-8):
    """Min-max normalize per-sample scores [B, N] into [0, 1]."""
    s_min = scores.min(dim=1, keepdim=True)[0]
    s_max = scores.max(dim=1, keepdim=True)[0]
    return (scores - s_min) / (s_max - s_min).clamp(min=eps)


# ================================================================
# 5. SALIENCY-GUIDED MASKING 
# ================================================================

def saliency_guided_masking(saliency, r_mask=0.75, rho=0.70):
    """
    N = H*W / P^2
    M_tot = floor(r_mask * N)
    M_sal = floor(rho * M_tot)
    M_rnd = M_tot - M_sal

    Selects M_sal highest-saliency patches, then uniformly samples M_rnd
    from the remaining unselected patches.
    Returns ids_keep (V^(b)), ids_restore, and binary mask (1 for M^(b)).
    """
    B, N = saliency.shape
    m_tot = int(math.floor(r_mask * N))
    m_sal = int(math.floor(rho * m_tot))
    m_rnd = m_tot - m_sal
    n_vis = N - m_tot

    all_indices = torch.arange(N, device=saliency.device)
    visible_list = []
    masked_list = []

    for b in range(B):
        sorted_idx = torch.argsort(saliency[b], descending=True)
        sal_masked = sorted_idx[:m_sal]

        selected_sal = torch.zeros(N, dtype=torch.bool, device=saliency.device)
        selected_sal[sal_masked] = True
        unselected = all_indices[~selected_sal]

        perm = torch.randperm(unselected.numel(), device=saliency.device)
        shuffled_unselected = unselected[perm]

        rnd_masked = shuffled_unselected[:m_rnd]
        visible = shuffled_unselected[m_rnd:]
        masked = torch.cat([sal_masked, rnd_masked], dim=0)

        visible_list.append(visible)
        masked_list.append(masked)

    ids_keep = torch.stack(visible_list, dim=0)
    ids_mask = torch.stack(masked_list, dim=0)

    ids_shuffle = torch.cat([ids_keep, ids_mask], dim=1)
    ids_restore = torch.argsort(ids_shuffle, dim=1)

    mask = torch.cat([
        torch.zeros(B, n_vis, device=saliency.device),
        torch.ones(B, m_tot, device=saliency.device)
    ], dim=1)
    mask = torch.gather(mask, dim=1, index=ids_restore)

    return ids_keep, ids_restore, mask


# ================================================================
# 6. SG-MAE MODEL 
# ================================================================

class SGMAE(nn.Module):
    def __init__(
        self,
        encoder_name="vit_tiny_patch16_224",
        image_size=224,
        patch_size=16,
        channels=3,
        r_mask=0.75,
        rho=0.70,
        alpha=0.50,
        decoder_embed_dim=192,
        decoder_depth=4,
        decoder_num_heads=3
    ):
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.channels = channels
        self.r_mask = r_mask
        self.rho = rho
        self.alpha = alpha

        # ViT-Tiny encoder (E) with patch projection layer (E_proj)
        self.encoder = timm.create_model(
            encoder_name,
            pretrained=False,
            num_classes=0
        )
        self.num_patches = self.encoder.patch_embed.num_patches
        self.encoder_embed_dim = self.encoder.num_features

        # Decoder (D) + mask token (e_mask) + linear head
        self.decoder_embed = nn.Linear(self.encoder_embed_dim, decoder_embed_dim)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, decoder_embed_dim))
        self.decoder_pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches + 1, decoder_embed_dim)
        )
        self.decoder_blocks = nn.ModuleList([
            Block(
                decoder_embed_dim,
                decoder_num_heads,
                mlp_ratio=4.0,
                qkv_bias=True,
                norm_layer=nn.LayerNorm
            )
            for _ in range(decoder_depth)
        ])
        self.decoder_norm = nn.LayerNorm(decoder_embed_dim)
        self.decoder_pred = nn.Linear(
            decoder_embed_dim,
            patch_size * patch_size * channels
        )

        nn.init.trunc_normal_(self.mask_token, std=0.02)
        nn.init.trunc_normal_(self.decoder_pos_embed, std=0.02)
        nn.init.xavier_uniform_(self.decoder_embed.weight)
        nn.init.zeros_(self.decoder_embed.bias)
        nn.init.xavier_uniform_(self.decoder_pred.weight)
        nn.init.zeros_(self.decoder_pred.bias)

    def compute_fused_saliency(self, patches_x, z_proj):
        """
        sigma^2_{pix,i} from patches x_i^{(b)} and sigma^2_{emb,i} across dims of z_i^{(b)},
        min-max normalized to S_tilde_pix, S_tilde_emb, then fused via alpha.
        """
        sigma2_pix = patches_x.var(dim=-1, unbiased=False)
        sigma2_emb = z_proj.var(dim=-1, unbiased=False)

        s_pix_norm = minmax_normalize(sigma2_pix)
        s_emb_norm = minmax_normalize(sigma2_emb)

        return self.alpha * s_pix_norm + (1.0 - self.alpha) * s_emb_norm

    def forward_encoder(self, z_proj, ids_keep):
        """Encode visible patches: Z_V = E(z_V + E_{pos,V})."""
        x = z_proj + self.encoder.pos_embed[:, 1:, :]

        ids_keep_expanded = ids_keep.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        x = torch.gather(x, dim=1, index=ids_keep_expanded)

        cls_token = self.encoder.cls_token + self.encoder.pos_embed[:, :1, :]
        cls_tokens = cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)

        x = self.encoder.pos_drop(x)
        x = self.encoder.patch_drop(x)
        x = self.encoder.norm_pre(x)

        for block in self.encoder.blocks:
            x = block(x)

        x = self.encoder.norm(x)
        return x

    def forward_decoder(self, encoded, ids_restore):
        """Restore Z_full with e_mask and predict X_hat = Linear(D(Z_full))."""
        x = self.decoder_embed(encoded)

        cls_token = x[:, :1, :]
        visible_tokens = x[:, 1:, :]

        B = x.shape[0]
        num_masked = self.num_patches - visible_tokens.shape[1]
        mask_tokens = self.mask_token.repeat(B, num_masked, 1)

        x = torch.cat([visible_tokens, mask_tokens], dim=1)
        ids_restore_expanded = ids_restore.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        x = torch.gather(x, dim=1, index=ids_restore_expanded)

        x = x + self.decoder_pos_embed[:, 1:, :]
        cls_token = cls_token + self.decoder_pos_embed[:, :1, :]
        x = torch.cat([cls_token, x], dim=1)

        for block in self.decoder_blocks:
            x = block(x)

        x = self.decoder_norm(x)
        pred_patches = self.decoder_pred(x)[:, 1:, :]
        return pred_patches

    def compute_mae_loss(self, patches_x, pred_patches, mask):
        """L_MAE = (1 / (B * M_tot)) * sum_{b=1}^B sum_{i in M^(b)} ||x_i^{(b)} - x_hat_i^{(b)}||_2^2."""
        sq_l2 = (patches_x - pred_patches).pow(2).sum(dim=-1)
        return (sq_l2 * mask).sum() / mask.sum().clamp(min=1.0)

    def forward(self, batch_x):
        # Partition X^(b) into N non-overlapping patches {x_i^(b)}_{i=1}^N
        patches_x = patchify(batch_x, self.patch_size, self.channels)

        # Project patches: z_i^(b) = x_i^(b) E_proj
        z_proj = self.encoder.patch_embed(batch_x)

        # Saliency & saliency-guided mask
        saliency = self.compute_fused_saliency(patches_x, z_proj)
        ids_keep, ids_restore, mask = saliency_guided_masking(
            saliency, r_mask=self.r_mask, rho=self.rho
        )

        # Encode visible patches -> Restore full sequence -> Decode all patches
        encoded = self.forward_encoder(z_proj, ids_keep)
        pred_patches = self.forward_decoder(encoded, ids_restore)

        # Masked-patch L2 loss
        loss = self.compute_mae_loss(patches_x, pred_patches, mask)
        return loss, pred_patches, mask, saliency


# ================================================================
# 7. SCHEDULER & VISUALIZATION
# ================================================================

def build_scheduler(optimizer, total_epochs, warmup_epochs=0, base_lr=1.5e-4, min_lr=1e-6):
    cosine_epochs = max(1, total_epochs - warmup_epochs)
    cosine = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cosine_epochs, eta_min=min_lr
    )
    if warmup_epochs <= 0:
        return cosine

    warmup = optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=min_lr / base_lr,
        end_factor=1.0,
        total_iters=warmup_epochs
    )
    return optim.lr_scheduler.SequentialLR(
        optimizer,
        schedulers=[warmup, cosine],
        milestones=[warmup_epochs]
    )


@torch.no_grad()
def save_reconstruction_grid(model, loader, mean, std, device, output_path):
    model.eval()
    normalized_images, raw_images = next(iter(loader))
    normalized_images = normalized_images.to(device)
    raw_images = raw_images.to(device)

    _, pred_norm_patches, mask, _ = model(normalized_images)

    mean_t = torch.tensor(mean, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(std, device=device).view(1, 3, 1, 1)

    reconstructed_norm = unpatchify(pred_norm_patches, PATCH_SIZE, CHANNELS)
    reconstructed_raw = (reconstructed_norm * std_t + mean_t).clamp(0, 1)

    raw_patches = patchify(raw_images, PATCH_SIZE, CHANNELS)
    masked_raw = unpatchify(raw_patches * (1.0 - mask.unsqueeze(-1)), PATCH_SIZE, CHANNELS)

    comparison = torch.cat([raw_images, masked_raw, reconstructed_raw], dim=0)
    save_image(comparison, output_path, nrow=raw_images.shape[0])
    model.train()


# ================================================================
# 8. TRAINING LOOP
# ================================================================

def main():
    set_seed(SEED)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    print("Device:", DEVICE)

    image_paths = collect_image_paths(DATASET_PATH)
    if len(image_paths) == 0:
        raise RuntimeError(f"No images found in dataset directory: {DATASET_PATH}")

    print(f"Number of pretraining images: {len(image_paths)}")
    dataset_mean, dataset_std = load_dataset_statistics(image_paths)

    train_dataset = PretrainingDataset(
        image_paths=image_paths,
        mean=dataset_mean,
        std=dataset_std,
        image_size=IMAGE_SIZE
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(DEVICE.type == "cuda"),
        drop_last=True,
        persistent_workers=NUM_WORKERS > 0
    )

    model = SGMAE(
        encoder_name=ENCODER_NAME,
        image_size=IMAGE_SIZE,
        patch_size=PATCH_SIZE,
        channels=CHANNELS,
        r_mask=R_MASK,
        rho=RHO,
        alpha=ALPHA,
        decoder_embed_dim=DECODER_EMBED_DIM,
        decoder_depth=DECODER_DEPTH,
        decoder_num_heads=DECODER_NUM_HEADS
    ).to(DEVICE)

    optimizer = optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = build_scheduler(
        optimizer=optimizer,
        total_epochs=EPOCHS,
        warmup_epochs=WARMUP_EPOCHS,
        base_lr=LEARNING_RATE,
        min_lr=MIN_LR
    )

    config = {
        "algorithm": "SG-MAE Pretraining",
        "encoder": ENCODER_NAME,
        "image_size": IMAGE_SIZE,
        "patch_size": PATCH_SIZE,
        "r_mask": R_MASK,
        "rho": RHO,
        "alpha": ALPHA,
        "decoder_embed_dim": DECODER_EMBED_DIM,
        "decoder_depth": DECODER_DEPTH,
        "decoder_num_heads": DECODER_NUM_HEADS,
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "warmup_epochs": WARMUP_EPOCHS,
        "learning_rate": LEARNING_RATE,
        "min_lr": MIN_LR,
        "weight_decay": WEIGHT_DECAY,
        "grad_clip_norm": GRAD_CLIP_NORM,
        "dataset_mean": dataset_mean,
        "dataset_std": dataset_std
    }

    start_epoch = 0
    best_loss = float("inf")

    if RESUME and os.path.exists(CHECKPOINT_PATH):
        print("\nLoading checkpoint...")
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_loss = checkpoint.get("best_loss", float("inf"))
        print(f"Resuming at epoch {start_epoch + 1}")

    print("\nStarting SG-MAE pretraining...\n")
    for epoch in range(start_epoch, EPOCHS):
        model.train()
        running_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{EPOCHS}]")
        for normalized_images, _ in progress_bar:
            batch_x = normalized_images.to(DEVICE, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            loss, _, _, _ = model(batch_x)
            loss.backward()

            if GRAD_CLIP_NORM is not None and GRAD_CLIP_NORM > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_NORM)

            optimizer.step()
            running_loss += loss.item()

            progress_bar.set_postfix({
                "loss": f"{loss.item():.4f}",
                "lr": f"{optimizer.param_groups[0]['lr']:.2e}"
            })

        epoch_loss = running_loss / len(train_loader)
        scheduler.step()
        print(f"\nEpoch [{epoch + 1}/{EPOCHS}] Average Loss: {epoch_loss:.6f}")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "best_loss": min(best_loss, epoch_loss),
            "config": config
        }
        torch.save(checkpoint, CHECKPOINT_PATH)

        if epoch_loss < best_loss:
            best_loss = epoch_loss
            torch.save(model.encoder.state_dict(), os.path.join(OUTPUT_DIR, "best_encoder.pth"))
            torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "best_sgmae_model.pth"))
            print("Best model updated.")

        if (epoch + 1) % 10 == 0:
            torch.save(
                model.encoder.state_dict(),
                os.path.join(OUTPUT_DIR, f"encoder_epoch_{epoch + 1}.pth")
            )

        if (epoch + 1) % SAVE_RECONSTRUCTION_EVERY == 0 or epoch == 0:
            reconstruction_path = os.path.join(
                OUTPUT_DIR, f"reconstruction_epoch_{epoch + 1}.png"
            )
            save_reconstruction_grid(
                model, train_loader, dataset_mean, dataset_std, DEVICE, reconstruction_path
            )
            print("Reconstruction visualization saved:", reconstruction_path)

    torch.save(model.encoder.state_dict(), os.path.join(OUTPUT_DIR, "final_encoder.pth"))
    torch.save(model.state_dict(), os.path.join(OUTPUT_DIR, "final_sgmae_model.pth"))

    with open(os.path.join(OUTPUT_DIR, "config.json"), "w") as file:
        json.dump(config, file, indent=4)

    print("\n==========================================")
    print("SG-MAE PRETRAINING COMPLETED")
    print("==========================================")
    print("Best training loss:", best_loss)
    print("Output directory:", OUTPUT_DIR)


if __name__ == "__main__":
    main()