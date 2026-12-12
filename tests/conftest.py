"""Fixtures and the skips that keep the suite runnable without the data."""

from __future__ import annotations

import numpy as np
import pytest

from catchlens import frames, nets, sources


def _have(domain: str) -> bool:
    try:
        return bool(sources.source(domain).directory.glob("*.parquet")) and any(
            sources.source(domain).directory.glob("*.parquet")
        )
    except Exception:
        return False


needs_water = pytest.mark.skipif(
    not _have("water"), reason="run `catchlens fetch` first"
)
needs_deck = pytest.mark.skipif(
    not _have("deck"), reason="run `catchlens fetch` first"
)
needs_torch = pytest.mark.skipif(
    not nets.available(), reason="install the `deep` extra for the networks"
)


@pytest.fixture
def toy_frame():
    """A frame with three fish in known places and one blemish."""
    return frames.Frame(
        domain="water",
        shard=__import__("pathlib").Path("data_train-00000.parquet"),
        row=0,
        image_id=1,
        split="train",
        width=640,
        height=640,
        boxes=np.array(
            [[100.0, 100.0, 20.0, 20.0],
             [300.0, 300.0, 20.0, 20.0],
             [500.0, 120.0, 20.0, 20.0],
             [40.0, 600.0, 8.0, 8.0]]
        ),
        categories=np.array([1, 1, 1, 2]),
    )


@pytest.fixture
def toy_images():
    """A small stack of random frames, for shape and plumbing checks."""
    return np.random.default_rng(0).integers(0, 256, (6, 256, 256, 3), dtype=np.uint8)
