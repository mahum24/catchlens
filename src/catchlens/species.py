"""Telling one species from another, which is the half that decides compliance.

Counting a haul says how much. A quota, a landing obligation and a protected
species all turn on what. The ``deck`` domain is one fish filling about a third
of the frame against a flat background, labelled with one of nineteen species --
the view a camera over a sorting table gets, and a much easier image than the
water the fish came out of.

Easier does not mean solved. Nineteen classes are badly unbalanced here, the
rarest appearing a tenth as often as the commonest, so plain accuracy can be
bought by ignoring the rare species. Everything is therefore reported as
balanced accuracy -- the mean of the per-class recalls -- alongside it.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from . import cache
from . import frames as frames_module

#: Input side for the classifier. One fish fills a third of the frame, so the
#: discriminating evidence survives this easily; the counter needs four times
#: the resolution because its targets are a few pixels across.
SIDE = 128

CLASSES = len(frames_module.CLASS_NAMES["deck"])


def label_of(frame: frames_module.Frame) -> int:
    """Which species a frame shows, as a zero-based class index.

    A handful of frames carry more than one box. The largest is taken, on the
    grounds that a camera over a sorting table is looking at the fish in front
    of it; frames with no box at all are dropped by :func:`dataset`.
    """
    if frame.count == 0:
        return -1
    areas = frame.boxes[:, 2] * frame.boxes[:, 3]
    return int(frame.categories[int(np.argmax(areas))]) - 1


def dataset(split: dict[str, list[frames_module.Frame]], *, side: int = SIDE):
    """Cached pixels and labels for each part of a split, unlabelled frames dropped."""
    array = cache.load("deck", side)
    positions = cache.index_of("deck")
    out = {}
    for name, part in split.items():
        kept = [f for f in part if f.count > 0]
        rows = [positions[(f.shard.name, f.row)] for f in kept]
        out[name] = (
            np.asarray(array[rows]),
            np.asarray([label_of(f) for f in kept], dtype=np.int64),
        )
    return out


def balanced_accuracy(truth: np.ndarray, predicted: np.ndarray, classes: int = CLASSES) -> float:
    """Mean per-class recall."""
    recalls = []
    for label in range(classes):
        mask = truth == label
        if mask.any():
            recalls.append(float((predicted[mask] == label).mean()))
    return float(np.mean(recalls)) if recalls else 0.0


def score(truth: np.ndarray, predicted: np.ndarray, classes: int = CLASSES) -> dict:
    """Accuracy, balanced accuracy, and how far the worst class falls behind."""
    per_class = []
    for label in range(classes):
        mask = truth == label
        if mask.any():
            per_class.append(float((predicted[mask] == label).mean()))
    return {
        "images": int(len(truth)),
        "accuracy": round(float((truth == predicted).mean()), 4),
        "balanced_accuracy": round(float(np.mean(per_class)), 4) if per_class else 0.0,
        "worst_class_recall": round(float(np.min(per_class)), 4) if per_class else 0.0,
        "classes_never_predicted": int(
            sum(1 for label in range(classes) if not (predicted == label).any())
        ),
    }


class MajorityClass:
    """Always answer with the commonest species.

    The floor. Its balanced accuracy is one over the number of classes however
    good its plain accuracy looks, which is the point of reporting both.
    """

    def __init__(self) -> None:
        self.label = 0

    def fit(self, images: np.ndarray, labels: np.ndarray) -> "MajorityClass":
        self.label = int(np.bincount(labels, minlength=CLASSES).argmax())
        return self

    def predict(self, images: np.ndarray) -> np.ndarray:
        return np.full(len(images), self.label, dtype=np.int64)


def hand_features(images: np.ndarray) -> np.ndarray:
    """Colour and gradient statistics, computed without learning anything.

    Thirty-five numbers per image: the distribution of each colour channel,
    where the energy sits across four scales of gradient, and a coarse shape
    summary from the image's second moments. If a small network cannot beat
    this it has not earned the compute it costs on the vessel.
    """
    out = []
    for image in images:
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        row: list[float] = []
        for channel in range(3):
            values = pixels[..., channel]
            row.extend(
                [
                    float(values.mean()),
                    float(values.std()),
                    float(np.percentile(values, 10)),
                    float(np.percentile(values, 90)),
                ]
            )
        grey = pixels.mean(axis=2)
        for sigma in (1.0, 2.0, 4.0, 8.0):
            smoothed = ndimage.gaussian_filter(grey, sigma)
            gx = ndimage.sobel(smoothed, axis=1)
            gy = ndimage.sobel(smoothed, axis=0)
            magnitude = np.hypot(gx, gy)
            row.extend(
                [
                    float(magnitude.mean()),
                    float(magnitude.std()),
                    float(np.percentile(magnitude, 95)),
                ]
            )
        bright = grey > grey.mean()
        if bright.any():
            ys, xs = np.nonzero(bright)
            row.extend(
                [
                    float(ys.mean() / grey.shape[0]),
                    float(xs.mean() / grey.shape[1]),
                    float(ys.std() / grey.shape[0]),
                    float(xs.std() / grey.shape[1]),
                    float(bright.mean()),
                ]
            )
        else:
            row.extend([0.5, 0.5, 0.0, 0.0, 0.0])
        row.extend(
            [
                float(grey.mean()),
                float(grey.std()),
                float(np.percentile(grey, 5)),
                float(np.percentile(grey, 95)),
                float(np.abs(np.diff(grey, axis=0)).mean()),
                float(np.abs(np.diff(grey, axis=1)).mean()),
            ]
        )
        out.append(row)
    return np.asarray(out, dtype=np.float32)
