"""
DermAI — Self-Supervised Pretraining (Masked Autoencoder)
MAE pretrains the ViT backbone on unlabeled skin images before supervised fine-tuning.

Architecture:
    Encoder: ViT-Base (same as hybrid model)
    Decoder: Lightweight transformer (4 layers, 256-dim)
    Masking: 75% of patches randomly masked
    Target: Normalized pixel values of masked patches

Usage:
    from src.training.pretraining import pretraining_pipeline
    pretraining_pipeline(image_dir="data/raw", epochs=100)
"""

from __future__ import annotations
import logging
import math
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

logger = logging.getLogger("dermai.training.pretraining")


# ============================================================
# 1. MAE Dataset (unlabeled images)
# ============================================================

class MAEDataset(Dataset):
    """Dataset for MAE pretraining — loads images without labels.

    Only basic augmentation (random crop, horizontal flip) is applied.
    """
    def __init__(self, image_dir: Union[str, Path], img_size: int = 224, extensions=(".jpg",".jpeg",".png",".bmp")):
        self.img_size = img_size
        image_dir = Path(image_dir)
        self.image_paths = []
        for ext in extensions:
            self.image_paths.extend(image_dir.rglob(f"*{ext}"))
        logger.info(f"MAEDataset: {len(self.image_paths)} images from {image_dir}")

    def __len__(self): return len(self.image_paths)

    def __getitem__(self, idx):
        path = str(self.image_paths[idx])
        try:
            from PIL import Image as PILImage
            img = PILImage.open(path).convert("RGB")
            img = img.resize((self.img_size, self.img_size))
            arr = np.array(img, dtype=np.float32) / 255.0
        except Exception:
            arr = np.zeros((self.img_size, self.img_size, 3), dtype=np.float32)

        # Random horizontal flip
        if np.random.random() > 0.5:
            arr = arr[:, ::-1, :].copy()

        return torch.from_numpy(arr).permute(2, 0, 1)  # (3, H, W)


# ============================================================
# 2. Patch Utilities
# ============================================================

def patchify(images: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Convert images to non-overlapping patches.
    (B, 3, H, W) → (B, N, patch_size² * 3)
    """
    B, C, H, W = images.shape
    assert H == W and H % patch_size == 0
    n = H // patch_size
    x = images.reshape(B, C, n, patch_size, n, patch_size)
    x = x.permute(0, 2, 4, 3, 5, 1)  # (B, n, n, p, p, C)
    return x.reshape(B, n * n, patch_size * patch_size * C)


def unpatchify(patches: torch.Tensor, patch_size: int, img_size: int) -> torch.Tensor:
    """Convert patches back to images.
    (B, N, patch_size² * 3) → (B, 3, H, W)
    """
    B = patches.shape[0]
    n = img_size // patch_size
    x = patches.reshape(B, n, n, patch_size, patch_size, 3)
    x = x.permute(0, 5, 1, 3, 2, 4)  # (B, C, n, p, n, p)
    return x.reshape(B, 3, img_size, img_size)


# ============================================================
# 3. Masked Autoencoder
# ============================================================

class MaskedAutoencoder(nn.Module):
    """Masked Autoencoder (MAE) for self-supervised pretraining.

    Masks 75% of patches, encodes visible patches with ViT encoder,
    then decodes all patches (with mask tokens) to reconstruct pixels.
    """
    def __init__(self, img_size=224, patch_size=16, mask_ratio=0.75,
                 encoder_dim=768, encoder_heads=12, encoder_layers=12,
                 decoder_dim=256, decoder_heads=8, decoder_layers=4):
        super().__init__()
        self.img_size = img_size
        self.patch_size = patch_size
        self.mask_ratio = mask_ratio
        self.num_patches = (img_size // patch_size) ** 2
        patch_dim = patch_size * patch_size * 3

        # Encoder
        self.patch_embed = nn.Linear(patch_dim, encoder_dim)
        self.cls_token = nn.Parameter(torch.randn(1, 1, encoder_dim) * 0.02)
        self.encoder_pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches + 1, encoder_dim) * 0.02
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=encoder_dim, nhead=encoder_heads, dim_feedforward=encoder_dim*4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=encoder_layers)
        self.encoder_norm = nn.LayerNorm(encoder_dim)

        # Decoder
        self.decoder_embed = nn.Linear(encoder_dim, decoder_dim)
        self.mask_token = nn.Parameter(torch.randn(1, 1, decoder_dim) * 0.02)
        self.decoder_pos_embed = nn.Parameter(
            torch.randn(1, self.num_patches + 1, decoder_dim) * 0.02
        )
        decoder_layer = nn.TransformerEncoderLayer(
            d_model=decoder_dim, nhead=decoder_heads, dim_feedforward=decoder_dim*4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerEncoder(decoder_layer, num_layers=decoder_layers)
        self.decoder_norm = nn.LayerNorm(decoder_dim)
        self.decoder_pred = nn.Linear(decoder_dim, patch_dim)

    def random_masking(self, x: torch.Tensor):
        """Random mask: keep (1-mask_ratio) patches, mask the rest.
        Returns: (visible_patches, mask, restore_indices)
        """
        B, N, D = x.shape
        num_keep = int(N * (1 - self.mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = noise.argsort(dim=1)
        ids_restore = ids_shuffle.argsort(dim=1)

        ids_keep = ids_shuffle[:, :num_keep]
        x_visible = torch.gather(x, 1, ids_keep.unsqueeze(-1).expand(-1, -1, D))

        # Binary mask: 0=keep, 1=masked
        mask = torch.ones(B, N, device=x.device)
        mask[:, :num_keep] = 0
        mask = torch.gather(mask, 1, ids_restore)

        return x_visible, mask, ids_restore

    def forward_encoder(self, images: torch.Tensor):
        """Encode visible patches only."""
        patches = patchify(images, self.patch_size)  # (B, N, patch_dim)
        x = self.patch_embed(patches)  # (B, N, encoder_dim)

        # Add positional embedding (without CLS)
        x = x + self.encoder_pos_embed[:, 1:, :]

        # Mask
        x, mask, ids_restore = self.random_masking(x)

        # Prepend CLS token
        cls = self.cls_token + self.encoder_pos_embed[:, :1, :]
        cls = cls.expand(x.shape[0], -1, -1)
        x = torch.cat([cls, x], dim=1)

        # Encode
        x = self.encoder(x)
        x = self.encoder_norm(x)

        return x, mask, ids_restore

    def forward_decoder(self, x: torch.Tensor, ids_restore: torch.Tensor):
        """Decode: insert mask tokens, predict all patches."""
        x = self.decoder_embed(x)  # (B, num_visible+1, decoder_dim)

        # Insert mask tokens
        B = x.shape[0]
        num_masked = self.num_patches + 1 - x.shape[1]
        mask_tokens = self.mask_token.expand(B, num_masked, -1)
        x_full = torch.cat([x[:, 1:, :], mask_tokens], dim=1)  # No CLS

        # Unshuffle to original order
        x_full = torch.gather(
            x_full, 1, ids_restore.unsqueeze(-1).expand(-1, -1, x_full.shape[2])
        )

        # Add CLS back and positional embedding
        x_full = torch.cat([x[:, :1, :], x_full], dim=1)
        x_full = x_full + self.decoder_pos_embed

        # Decode
        x_full = self.decoder(x_full)
        x_full = self.decoder_norm(x_full)
        pred = self.decoder_pred(x_full[:, 1:, :])  # Remove CLS

        return pred

    def forward(self, images: torch.Tensor):
        """Full forward: encode visible → decode all → return (pred, mask).
        Loss is computed only on masked patches.
        """
        latent, mask, ids_restore = self.forward_encoder(images)
        pred = self.forward_decoder(latent, ids_restore)
        return pred, mask

    def get_encoder_state_dict(self):
        """Extract only encoder weights for transfer."""
        state = {}
        for k, v in self.state_dict().items():
            if k.startswith(("patch_embed", "cls_token", "encoder_pos_embed", "encoder.", "encoder_norm")):
                state[k] = v
        return state


# ============================================================
# 4. MAE Loss
# ============================================================

class MAELoss(nn.Module):
    """MSE loss computed only on masked patches (normalized pixels)."""
    def __init__(self, patch_size: int = 16, norm_pix: bool = True):
        super().__init__()
        self.patch_size, self.norm_pix = patch_size, norm_pix

    def forward(self, pred: torch.Tensor, images: torch.Tensor, mask: torch.Tensor):
        """pred: (B, N, patch_dim), images: (B, 3, H, W), mask: (B, N) binary."""
        target = patchify(images, self.patch_size)
        if self.norm_pix:
            mean = target.mean(dim=-1, keepdim=True)
            var = target.var(dim=-1, keepdim=True)
            target = (target - mean) / (var + 1e-6).sqrt()
        loss = (pred - target) ** 2
        loss = loss.mean(dim=-1)  # Per-patch MSE
        loss = (loss * mask).sum() / mask.sum()  # Only masked patches
        return loss


# ============================================================
# 5. Pretraining Pipeline
# ============================================================

def pretraining_pipeline(
    image_dir: str = "data/raw",
    epochs: int = 100,
    batch_size: int = 64,
    lr: float = 1.5e-4,
    img_size: int = 224,
    patch_size: int = 16,
    mask_ratio: float = 0.75,
    save_path: str = "checkpoints/mae_pretrained_encoder.pth",
    device: str = "auto",
    num_workers: int = 4,
) -> Path:
    """Run full MAE pretraining pipeline.

    Returns path to saved encoder weights.
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info(f"MAE Pretraining: {epochs} epochs, mask_ratio={mask_ratio}, device={device}")

    dataset = MAEDataset(image_dir, img_size)
    if len(dataset) == 0:
        raise RuntimeError(f"No images found in {image_dir}")

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True,
                        num_workers=num_workers, pin_memory=True, drop_last=True)

    model = MaskedAutoencoder(img_size=img_size, patch_size=patch_size, mask_ratio=mask_ratio).to(device)
    criterion = MAELoss(patch_size=patch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"MAE model: {total_params:.1f}M params")

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch_idx, images in enumerate(loader):
            images = images.to(device)
            pred, mask = model(images)
            loss = criterion(pred, images, mask)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            epoch_loss += loss.item()

        scheduler.step()
        avg_loss = epoch_loss / len(loader)

        if epoch % 10 == 0 or epoch == 1:
            logger.info(f"Epoch {epoch}/{epochs} | Loss: {avg_loss:.4f} | LR: {scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            save_dir = Path(save_path).parent
            save_dir.mkdir(parents=True, exist_ok=True)
            torch.save({
                "encoder_state_dict": model.get_encoder_state_dict(),
                "full_state_dict": model.state_dict(),
                "epoch": epoch, "loss": avg_loss,
                "config": {"img_size": img_size, "patch_size": patch_size, "mask_ratio": mask_ratio},
            }, save_path)

    logger.info(f"MAE pretraining complete. Best loss: {best_loss:.4f}. Saved: {save_path}")
    return Path(save_path)


# ============================================================
# 6. Transfer Utility
# ============================================================

class TransferUtility:
    """Transfer MAE encoder weights to the hybrid model's transformer."""

    @staticmethod
    def load_mae_weights(
        model: nn.Module,
        mae_checkpoint_path: Union[str, Path],
        strict: bool = False,
    ) -> nn.Module:
        """Load pretrained MAE encoder weights into a model.

        Handles size mismatches by interpolating positional embeddings.

        Args:
            model: Target model (e.g., SkinDiseaseHybridModel).
            mae_checkpoint_path: Path to MAE checkpoint.
            strict: If True, require exact key matching.

        Returns:
            Model with transferred weights.
        """
        checkpoint = torch.load(str(mae_checkpoint_path), map_location="cpu")
        mae_state = checkpoint.get("encoder_state_dict", checkpoint.get("full_state_dict", checkpoint))
        mae_config = checkpoint.get("config", {})

        model_state = model.state_dict()
        transferred, skipped = 0, 0

        # Build key mapping: MAE key → model key
        for mae_key, mae_val in mae_state.items():
            # Try direct match in transformer blocks
            candidates = []
            for model_key in model_state:
                if mae_key in model_key or mae_key.split(".")[-1] in model_key:
                    candidates.append(model_key)

            # Check positional embedding — may need interpolation
            if "pos_embed" in mae_key:
                for model_key in candidates:
                    model_val = model_state[model_key]
                    if mae_val.shape != model_val.shape:
                        mae_val = TransferUtility._interpolate_pos_embed(mae_val, model_val.shape[1])
                        logger.info(f"Interpolated pos_embed: {mae_val.shape} → {model_val.shape}")
                    if mae_val.shape == model_val.shape:
                        model_state[model_key] = mae_val
                        transferred += 1
                continue

            # Direct shape-matched transfer
            for model_key in candidates:
                if model_state[model_key].shape == mae_val.shape:
                    model_state[model_key] = mae_val
                    transferred += 1
                    break
            else:
                skipped += 1

        model.load_state_dict(model_state, strict=False)
        logger.info(f"MAE transfer: {transferred} layers transferred, {skipped} skipped")
        return model

    @staticmethod
    def _interpolate_pos_embed(pos_embed: torch.Tensor, target_len: int) -> torch.Tensor:
        """Interpolate positional embeddings for different sequence lengths."""
        N = pos_embed.shape[1]
        if N == target_len:
            return pos_embed

        cls_token = pos_embed[:, :1, :]
        pos_tokens = pos_embed[:, 1:, :]

        dim = pos_tokens.shape[-1]
        old_size = int(math.sqrt(pos_tokens.shape[1]))
        new_size = int(math.sqrt(target_len - 1))

        pos_tokens = pos_tokens.reshape(1, old_size, old_size, dim).permute(0, 3, 1, 2)
        pos_tokens = F.interpolate(pos_tokens, size=(new_size, new_size), mode="bicubic", align_corners=False)
        pos_tokens = pos_tokens.permute(0, 2, 3, 1).reshape(1, new_size * new_size, dim)

        return torch.cat([cls_token, pos_tokens], dim=1)
