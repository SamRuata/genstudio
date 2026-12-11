"""Shared plumbing: seeds, data, device, Supabase, image encoding.

Everything the VAE and the DDPM both need lives here, so that a
comparison between them is a comparison of the models and not of two
slightly different data pipelines or two slightly different ways of
turning a tensor into a PNG.

The image helpers matter more than they look. The provenance manifest
signs a SHA-256 of the exact PNG bytes returned to the caller, so the
bytes have to be produced one way, in one place. Two encoders that
differ by a metadata chunk produce two different hashes for the same
picture, and every signature downstream becomes unverifiable.
"""
from __future__ import annotations

import base64
import hashlib
import io
import os
import random
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import torch

SEED = 42
DEVICE = torch.device("cpu")          # no GPU here, and none on Render
IMAGE_SIZE = 28
CHANNELS = 1
DATASET = "mnist"

# A stored preview is capped at 14x14, half the native resolution.
#
# The 4 KB cap in the schema is not enough on its own: an MNIST PNG is a
# few hundred bytes, so a "thumbnail" at full size would never trip the
# limit and the database would be holding a byte-identical copy of the
# artifact the manifest commits to. Halving the resolution makes the
# preview genuinely a preview -- recognisable in an audit list, and not
# the thing that was delivered. A test enforces that they differ.
THUMBNAIL_MAX_SIDE = 14

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
ARTIFACT_DIR = ROOT / "artifacts"

for _d in (DATA_DIR, CKPT_DIR, ARTIFACT_DIR):
    _d.mkdir(exist_ok=True)


def set_seed(seed: int = SEED) -> None:
    """Seed every generator that can affect a result.

    Reproducibility is not a nicety in this project: the determinism test
    asserts that two DDPM samples drawn under the same seed are
    byte-identical, and the provenance manifest claims a sample can be
    regenerated from its recorded seed. Both are false if anything here
    is left unseeded.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(False)   # CPU conv needs this off
    torch.set_num_threads(max(1, (os.cpu_count() or 2)))


def seeded_generator(seed: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(int(seed))
    return g


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def mnist_loaders(batch_size: int = 128, seed: int = SEED):
    """MNIST, scaled to [0, 1], no augmentation.

    Deliberately no normalisation to mean/std: the VAE's decoder ends in a
    sigmoid and its reconstruction term is a Bernoulli log-likelihood, both
    of which assume pixels live in [0, 1]. The DDPM rescales to [-1, 1]
    itself, where the noise schedule expects to operate.
    """
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    tf = transforms.ToTensor()
    train = datasets.MNIST(str(DATA_DIR), train=True, download=True,
                           transform=tf)
    test = datasets.MNIST(str(DATA_DIR), train=False, download=True,
                          transform=tf)

    g = seeded_generator(seed)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=g,
                   num_workers=0, drop_last=True),
        DataLoader(test, batch_size=batch_size, shuffle=False,
                   num_workers=0),
    )


# ---------------------------------------------------------------------------
# Images: one encoder, used everywhere
# ---------------------------------------------------------------------------
def tensor_to_png_bytes(img: torch.Tensor) -> bytes:
    """One image tensor in [0, 1], shape (1, H, W) or (H, W), to PNG bytes.

    Pillow is told to write no metadata, because a timestamp chunk would
    change the bytes -- and therefore the hash -- between two otherwise
    identical generations.
    """
    from PIL import Image

    arr = img.detach().cpu().clamp(0, 1)
    if arr.dim() == 3:
        arr = arr.squeeze(0)
    a = (arr.numpy() * 255.0).round().astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(a, mode="L").save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def png_to_b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def thumbnail_b64(img: torch.Tensor, max_bytes: int = 4096,
                  max_side: int = THUMBNAIL_MAX_SIDE) -> str:
    """A reduced base64 PNG preview, always smaller than the artifact.

    Two limits, and they do different jobs. `max_side` guarantees the
    stored preview is a reduction rather than a copy, which is what makes
    "the database never holds the generated image" literally true at this
    resolution. `max_bytes` is a belt-and-braces check against the
    schema's CHECK constraint, so an insert can never be rejected for
    size -- it matters if the dataset is ever swapped for something
    larger than MNIST.
    """
    from PIL import Image

    arr = img.detach().cpu().clamp(0, 1)
    if arr.dim() == 3:
        arr = arr.squeeze(0)
    a = (arr.numpy() * 255.0).round().astype(np.uint8)
    pil = Image.fromarray(a, mode="L")

    size = min(pil.size[0], max_side)
    while True:
        buf = io.BytesIO()
        pil.resize((size, size), Image.NEAREST).save(buf, format="PNG")
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        if len(b64) <= max_bytes or size <= 8:
            return b64
        size = max(8, size // 2)


def save_grid(images: torch.Tensor, path: Path, nrow: int = 8,
              pad: int = 2) -> Path:
    """A grid of samples as one PNG, without pulling in torchvision.

    The API tier does not install torchvision, and keeping the grid code
    here means the same function works in a training script and in a test.
    """
    from PIL import Image

    imgs = images.detach().cpu().clamp(0, 1)
    if imgs.dim() == 4:
        imgs = imgs.squeeze(1)
    n, h, w = imgs.shape
    ncol = nrow
    nrows = (n + ncol - 1) // ncol

    canvas = np.zeros((nrows * (h + pad) + pad, ncol * (w + pad) + pad),
                      dtype=np.uint8)
    for i in range(n):
        r, c = divmod(i, ncol)
        y = pad + r * (h + pad)
        x = pad + c * (w + pad)
        canvas[y:y + h, x:x + w] = (imgs[i].numpy() * 255).round().astype(
            np.uint8)

    Image.fromarray(canvas, mode="L").save(path)
    return path


# ---------------------------------------------------------------------------
# Supabase
# ---------------------------------------------------------------------------
def supabase():
    from dotenv import load_dotenv
    from supabase import create_client

    load_dotenv()
    url = os.environ.get("SUPABASE_URL")
    key = os.environ.get("SUPABASE_SERVICE_KEY")
    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL / SUPABASE_SERVICE_KEY are not set -- check .env")
    return create_client(url, key)


def insert_run(client, row: dict) -> int:
    res = client.table("runs").insert(row).execute()
    return int(res.data[0]["id"])


def update_run(client, run_id: int, patch: dict) -> None:
    client.table("runs").update(patch).eq("id", run_id).execute()


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())