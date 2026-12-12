"""Decoding every image once instead of once per epoch.

Both domains arrive as JPEG bytes inside parquet. Decoding them on every pass
would make the JPEG decoder, not the network, the thing being measured. Each
domain is therefore decoded once at the size the model sees and written to a
memory-mapped array of unsigned bytes, which the training loop then reads
without touching the parquet again.

The cache is keyed by domain and side length, so changing the input resolution
builds a new cache rather than silently reusing the wrong one.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from . import frames as frames_module
from . import sources

CACHE = sources.DATA / "cache"


def path_for(domain: str, side: int) -> Path:
    return CACHE / f"{domain}_{side}.npy"


def meta_for(domain: str, side: int) -> Path:
    return CACHE / f"{domain}_{side}.json"


def build(domain: str, side: int, *, force: bool = False) -> Path:
    """Decode a domain to a ``(n, side, side, 3)`` byte array on disk."""
    target = path_for(domain, side)
    meta = meta_for(domain, side)
    all_frames = frames_module.frames(domain)
    if target.exists() and meta.exists() and not force:
        recorded = json.loads(meta.read_text())
        if recorded.get("images") == len(all_frames) and recorded.get("side") == side:
            return target

    CACHE.mkdir(parents=True, exist_ok=True)
    array = np.lib.format.open_memmap(
        target, mode="w+", dtype=np.uint8, shape=(len(all_frames), side, side, 3)
    )
    byte_sizes: list[int] = []
    for index, frame in enumerate(all_frames):
        image = frames_module.load_image(frame)
        byte_sizes.append(len(image.tobytes()))
        array[index] = np.asarray(image.resize((side, side), Image.BILINEAR))
        if index % 2000 == 1999:
            frames_module.release()
    array.flush()
    frames_module.release()
    meta.write_text(
        json.dumps({"domain": domain, "side": side, "images": len(all_frames)})
    )
    return target


def load(domain: str, side: int) -> np.ndarray:
    """The cached array, built if it is not already there."""
    build(domain, side)
    return np.load(path_for(domain, side), mmap_mode="r")


def index_of(domain: str) -> dict[tuple[str, int], int]:
    """Map each frame's (shard name, row) to its position in the cache."""
    return {
        (frame.shard.name, frame.row): position
        for position, frame in enumerate(frames_module.frames(domain))
    }
