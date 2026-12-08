"""Midnight features of every patch of the public tissue slide, added to its HDF5 patch grid.

Needs a GPU, torch and transformers, e.g.
`srun -p pot-hpi-gpu-batch --gpus=1 pixi run -e finetune-gpu python -m bp26.pca_slides.public_features`.
"""

import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import torch
from transformers import AutoModel

from bp26.pca_slides import data

BATCH = 64


def embed(model, images):
    """Midnight's slide-level embedding: the class token next to the mean of the patch tokens."""
    batch = torch.from_numpy(images).permute(0, 3, 1, 2).cuda().half() / 255
    tokens = model((batch - 0.5) / 0.5).last_hidden_state
    return torch.cat([tokens[:, 0], tokens[:, 1:].mean(1)], dim=-1).float().cpu().numpy()


def main(config_path):
    with open(config_path, "rb") as stream:
        config = tomllib.load(stream)
    stem = Path(config["cache"]) / "slides" / config["tissue_slide"]
    row = SimpleNamespace(wsi_path=f"{stem}.svs", path=f"{stem}.h5")
    corners, edge = data.patch_grid(row)
    model = AutoModel.from_pretrained(config["encoder_model"]).cuda().half().eval()
    features = []
    with torch.inference_mode():
        for start in range(0, len(corners), BATCH):
            images = data.read_patches(row, corners[start : start + BATCH], edge, 224)
            features.append(embed(model, images))
            print(f"{start + len(images)}/{len(corners)}", flush=True)
    with h5py.File(row.path, "a") as handle:
        if "features" in handle:
            del handle["features"]
        handle.create_dataset("features", data=np.concatenate(features))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "configs/pca-slides.toml")
