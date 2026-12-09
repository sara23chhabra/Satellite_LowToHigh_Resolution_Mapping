"""
The neural network for the SRM project (needs PyTorch).

You do not run this file. step3_train.py, step4_evaluate.py and step5_demo.py
import it, so it just has to sit in the same folder as them.

The network (about 0.93 million learnable numbers):

    LR image (4 bands, 32x32)
      -> first convolution            (4 -> 64 feature maps)
      -> 8 residual blocks            (learn the missing detail)
      -> 2x pixel-shuffle, twice      (32 -> 64 -> 128 pixels)
      -> last convolution             (64 -> 4 bands)
      -> ADD the bicubic-upsampled input
    SR image (4 bands, 128x128)

Because of the final "add the bicubic image" step, the network only has to
learn the DETAIL that bicubic misses. Before any training it outputs exactly
the bicubic image, so it starts level with the baseline and improves from there.
"""

import os
# If an operation is not supported on the Mac GPU, quietly use the CPU for it.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SCALE = 4
N_BANDS = 4
N_FEATURES = 64
N_BLOCKS = 8


class ResBlock(nn.Module):
    """Conv -> ReLU -> Conv, then add the block's input back (skip connection)."""

    def __init__(self, n):
        super().__init__()
        self.conv1 = nn.Conv2d(n, n, 3, padding=1)
        self.conv2 = nn.Conv2d(n, n, 3, padding=1)

    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))


class SRMNet(nn.Module):
    def __init__(self, n_bands=N_BANDS, n_features=N_FEATURES, n_blocks=N_BLOCKS):
        super().__init__()
        self.head = nn.Conv2d(n_bands, n_features, 3, padding=1)
        self.blocks = nn.Sequential(*[ResBlock(n_features) for _ in range(n_blocks)])
        self.body_end = nn.Conv2d(n_features, n_features, 3, padding=1)
        # Each stage: make 4x the channels, then pixel-shuffle rearranges them
        # into an image twice as wide and twice as tall.
        self.up = nn.Sequential(
            nn.Conv2d(n_features, n_features * 4, 3, padding=1), nn.PixelShuffle(2), nn.ReLU(),
            nn.Conv2d(n_features, n_features * 4, 3, padding=1), nn.PixelShuffle(2), nn.ReLU(),
        )
        self.tail = nn.Conv2d(n_features, n_bands, 3, padding=1)
        # Start the last layer at zero -> untrained network == bicubic.
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)

    def forward(self, x):
        base = F.interpolate(x, scale_factor=SCALE, mode="bicubic", align_corners=False)
        f = self.head(x)
        f = f + self.body_end(self.blocks(f))
        detail = self.tail(self.up(f))
        return base + detail


def pick_device():
    """Use the Mac GPU (mps) or an NVIDIA GPU (cuda) if there is one, else the CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def to_tensor(arr):
    """numpy (N, H, W, C) -> torch (N, C, H, W)."""
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(0, 3, 1, 2))).float()


def predict(model, lr, device, batch_size=16):
    """Run the model on numpy images (N, H, W, 4). Returns numpy (N, 4H, 4W, 4) in 0-1."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(lr), batch_size):
            x = to_tensor(lr[i:i + batch_size]).to(device)
            y = model(x).clamp(0.0, 1.0).cpu().numpy()
            out.append(y.transpose(0, 2, 3, 1))
    return np.concatenate(out).astype(np.float32)


def load_trained_model(checkpoint_path, device):
    """Load a trained model checkpoint saved by step3_train.py or fine-tuning."""
    if not os.path.exists(checkpoint_path):
        raise SystemExit("No trained model at %s\nRun step3_train.py first." % checkpoint_path)
    try:
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except TypeError:
        ckpt = torch.load(checkpoint_path, map_location="cpu")
    model = SRMNet(n_features=ckpt["n_features"], n_blocks=ckpt["n_blocks"])
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, ckpt
