"""What the sea does to a picture, and what that does to a model.

A model measured on the images it was trained on is measured in a laboratory.
A camera bolted to a working fishing vessel sees something else: the boat
moves, the light fails, spray lands on the housing, the water colours
everything green, and the link back to shore compresses whatever is sent.

Each degradation here is applied to the test images only, never to training,
unless an experiment says otherwise. They are simulations and the project says
so plainly: they are a way of asking which failure the model is least ready
for, not a claim about any particular vessel.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Callable

import numpy as np
from PIL import Image
from scipy import ndimage


@dataclass(frozen=True)
class Degradation:
    """One way a frame can go wrong, and how hard."""

    name: str
    strength: float
    apply: Callable[[np.ndarray, np.random.Generator], np.ndarray]
    why: str


def _motion_blur(image: np.ndarray, rng: np.random.Generator, length: int) -> np.ndarray:
    """Smear along one direction: the boat moved while the shutter was open."""
    angle = float(rng.uniform(0, np.pi))
    kernel = np.zeros((length, length), dtype=np.float32)
    centre = (length - 1) / 2.0
    for step in range(length):
        offset = step - centre
        row = int(round(centre + offset * np.sin(angle)))
        column = int(round(centre + offset * np.cos(angle)))
        if 0 <= row < length and 0 <= column < length:
            kernel[row, column] = 1.0
    kernel /= kernel.sum()
    out = np.empty_like(image, dtype=np.float32)
    for channel in range(image.shape[2]):
        out[..., channel] = ndimage.convolve(
            image[..., channel].astype(np.float32), kernel, mode="nearest"
        )
    return np.clip(out, 0, 255).astype(np.uint8)


#: Sensor read noise, as a share of full scale. A camera's read noise does not
#: get smaller when the scene gets darker, so the darker the frame the more of
#: it is noise -- which is why a halved exposure costs more than half the
#: information.
READ_NOISE = 0.035


def _low_light(image: np.ndarray, rng: np.random.Generator, gain: float) -> np.ndarray:
    """Darken the scene while leaving the sensor's own noise where it was."""
    dark = image.astype(np.float32) * gain
    noise = rng.normal(0.0, 255.0 * READ_NOISE, size=image.shape)
    return np.clip(dark + noise, 0, 255).astype(np.uint8)


def _colour_cast(image: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    """Pull the frame towards green-blue, the way water does."""
    water = np.array([1.0 - strength, 1.0, 1.0 - strength * 0.35], dtype=np.float32)
    return np.clip(image.astype(np.float32) * water, 0, 255).astype(np.uint8)


def _spray(image: np.ndarray, rng: np.random.Generator, coverage: float) -> np.ndarray:
    """Scatter droplets on the housing: small blurred, brightened discs."""
    out = image.astype(np.float32).copy()
    height, width = image.shape[:2]
    drops = int(coverage * height * width / 400)
    blurred = ndimage.gaussian_filter(out, (6, 6, 0))
    mask = np.zeros((height, width), dtype=np.float32)
    for _ in range(drops):
        row = int(rng.integers(0, height))
        column = int(rng.integers(0, width))
        radius = int(rng.integers(3, 9))
        top, bottom = max(0, row - radius), min(height, row + radius)
        left, right = max(0, column - radius), min(width, column + radius)
        ys, xs = np.ogrid[top:bottom, left:right]
        inside = (ys - row) ** 2 + (xs - column) ** 2 <= radius**2
        mask[top:bottom, left:right][inside] = 1.0
    mask = ndimage.gaussian_filter(mask, 1.0)[..., None]
    return np.clip(out * (1 - mask) + (blurred * 1.18) * mask, 0, 255).astype(np.uint8)


def _compression(image: np.ndarray, rng: np.random.Generator, quality: int) -> np.ndarray:
    """Round-trip through JPEG at the quality a narrow satellite link forces."""
    buffer = io.BytesIO()
    Image.fromarray(image).save(buffer, format="JPEG", quality=int(quality))
    buffer.seek(0)
    return np.asarray(Image.open(buffer).convert("RGB"))


#: The conditions a vessel camera actually meets, each at two strengths so the
#: result is a curve rather than a single point.
DEGRADATIONS: tuple[Degradation, ...] = (
    Degradation("motion blur", 5, lambda i, r: _motion_blur(i, r, 5),
                "the vessel pitches while the shutter is open"),
    Degradation("motion blur", 11, lambda i, r: _motion_blur(i, r, 11),
                "the same, in a heavier sea"),
    Degradation("low light", 0.45, lambda i, r: _low_light(i, r, 0.45),
                "dusk, or a hold lit by one working lamp"),
    Degradation("low light", 0.22, lambda i, r: _low_light(i, r, 0.22),
                "night work on deck"),
    Degradation("green water", 0.3, lambda i, r: _colour_cast(i, r, 0.3),
                "coastal water colours everything it is seen through"),
    Degradation("green water", 0.55, lambda i, r: _colour_cast(i, r, 0.55),
                "the same, in turbid water"),
    Degradation("spray on the lens", 0.4, lambda i, r: _spray(i, r, 0.4),
                "salt water lands on the housing and is not wiped"),
    Degradation("spray on the lens", 0.9, lambda i, r: _spray(i, r, 0.9),
                "the same, after an hour of it"),
    Degradation("heavy compression", 30, lambda i, r: _compression(i, r, 30),
                "the frame is squeezed to fit a narrow link"),
    Degradation("heavy compression", 12, lambda i, r: _compression(i, r, 12),
                "the same, on the narrowest link the company sells"),
)


def apply(images: np.ndarray, degradation: Degradation, *, seed: int = 0) -> np.ndarray:
    """Apply one degradation to a stack of images."""
    rng = np.random.default_rng(seed)
    return np.stack([degradation.apply(np.asarray(image), rng) for image in images])


def label(degradation: Degradation) -> str:
    """A readable name for one degradation at one strength."""
    return f"{degradation.name} ({degradation.strength})"
