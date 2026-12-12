"""Counting fish in water, where the fish are small and there are many of them.

A vessel's first question about a haul is how much of it there is. In the
``water`` domain the median fish covers under a fifth of one percent of the
frame and a single image can hold 77 of them, so a box detector is the wrong
shape of tool: at that size the box adds almost nothing over the point, and it
adds a great deal of training cost.

The task here is therefore a density map. The network predicts one channel at a
quarter of the input resolution whose sum is the count, and whose peaks are the
fish. That gives two things to measure rather than one: how far the count is
out, and whether the count was right for the right reason.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from . import cache
from . import frames as frames_module

#: Input side the network sees. The source images are 640 square.
SIDE = 256
#: The density map is produced at a quarter of that.
STRIDE = 4
#: Cells within this distance of a fish centre count as occupied, in
#: output-map cells. One cell of slack absorbs the rounding from 640 pixels
#: down to 64 without marking a neighbouring fish's cell as this fish's.
OCCUPIED_RADIUS = 1.0
#: A predicted point counts as a hit if it lands within this many pixels of a
#: real fish, measured in the original 640-pixel frame. The median fish is 27.7
#: pixels across, so this is about half a fish.
TOLERANCE = 14.0
#: Starting value for the heatmap threshold. The value actually used is fitted
#: on the validation part of the split by :func:`choose_floor`; this is only
#: the fallback for a model that was never fitted.
PEAK_FLOOR = 0.30

#: Thresholds tried when fitting. Spanning almost the whole probability range,
#: because where the best one sits depends on how confident the trained model
#: happens to be, which is not knowable in advance.
FLOOR_CANDIDATES = tuple(np.round(np.arange(0.05, 0.96, 0.05), 2))


@dataclass(frozen=True)
class Counts:
    """What one model scored on one set of images."""

    images: int
    count_mae: float
    count_rmse: float
    count_bias: float
    relative_error: float
    point_precision: float
    point_recall: float
    point_f1: float


def centres(frame: frames_module.Frame) -> np.ndarray:
    """Fish centres in the original frame, in pixels. Blemishes are excluded."""
    if frame.count == 0:
        return np.zeros((0, 2))
    keep = frame.categories == frames_module.FISH_CATEGORY
    boxes = frame.boxes[keep]
    if len(boxes) == 0:
        return np.zeros((0, 2))
    return np.stack(
        [boxes[:, 0] + boxes[:, 2] / 2.0, boxes[:, 1] + boxes[:, 3] / 2.0], axis=1
    )


def occupancy(frame: frames_module.Frame, *, side: int = SIDE, stride: int = STRIDE) -> np.ndarray:
    """A per-cell yes-or-no map: does a fish centre fall in or beside this cell?

    Trained against with a weighted cross-entropy rather than regressed as a
    density. With fish this small the squared error of a density map is
    minimised by predicting a flat map, and a network trained that way does
    exactly that; a yes-or-no target with the positives weighted up does not
    have that escape.
    """
    size = side // stride
    out = np.zeros((size, size), dtype=np.float32)
    points = centres(frame)
    if len(points) == 0:
        return out
    scale = size / 640.0
    radius = int(np.ceil(OCCUPIED_RADIUS))
    for x, y in points:
        column = int(np.clip(round(x * scale), 0, size - 1))
        row = int(np.clip(round(y * scale), 0, size - 1))
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                if dr * dr + dc * dc > OCCUPIED_RADIUS**2:
                    continue
                r, c = row + dr, column + dc
                if 0 <= r < size and 0 <= c < size:
                    out[r, c] = 1.0
    return out


#: Neighbourhood used to test whether a cell beats everything around it. The
#: centre is excluded deliberately: comparing a cell against a window that
#: includes itself makes every cell of a flat map a maximum, which handed the
#: constant-prediction baseline a point recall of 0.94 before it was fixed.
_NEIGHBOURHOOD = np.array(
    [[True, True, True], [True, False, True], [True, True, True]]
)


def peaks(map_: np.ndarray, *, floor: float = PEAK_FLOOR, absolute: bool = True) -> np.ndarray:
    """Strict local maxima of a density map, as (row, column) pairs.

    A cell is a peak only if it is greater than all eight of its neighbours.
    Requiring strictness matters more than it looks: a map with no structure
    has no peaks at all, which is the right answer, where a non-strict test
    would report one peak per cell.
    """
    if map_.max() <= 0:
        return np.zeros((0, 2))
    # Position is read from a lightly smoothed copy, so two adjacent cells of
    # one fish do not both qualify; the threshold is applied to the raw
    # probability, so "above 0.4" means what it says rather than meaning
    # "above 0.4 of whatever smoothing left behind".
    smoothed = ndimage.gaussian_filter(map_, 0.8, mode="constant")
    neighbour_max = ndimage.maximum_filter(
        smoothed, footprint=_NEIGHBOURHOOD, mode="constant"
    )
    cut = floor if absolute else floor * map_.max()
    found = (smoothed > neighbour_max) & (map_ > cut)
    rows, columns = np.nonzero(found)
    return np.stack([rows, columns], axis=1).astype(float)


def _match(predicted: np.ndarray, truth: np.ndarray, tolerance: float) -> int:
    """Greedy nearest-first matching between two point sets."""
    if len(predicted) == 0 or len(truth) == 0:
        return 0
    distances = np.linalg.norm(
        predicted[:, None, :] - truth[None, :, :], axis=2
    )
    pairs = np.dstack(np.unravel_index(np.argsort(distances, axis=None), distances.shape))[0]
    used_p: set[int] = set()
    used_t: set[int] = set()
    hits = 0
    for p, t in pairs:
        if distances[p, t] > tolerance:
            break
        if p in used_p or t in used_t:
            continue
        used_p.add(int(p))
        used_t.add(int(t))
        hits += 1
    return hits


def score(
    heatmaps: np.ndarray,
    counts: np.ndarray,
    truth_frames: list[frames_module.Frame],
    *,
    side: int = SIDE,
    stride: int = STRIDE,
    floor: float = PEAK_FLOOR,
) -> Counts:
    """Compare predicted heatmaps and counts against the real fish.

    The two are scored separately on purpose. A model can get a haul's total
    right while putting the fish in the wrong places, and a regulator looking
    at a disputed catch cares about both.
    """
    size = side // stride
    to_frame = 640.0 / size
    errors: list[float] = []
    relative: list[float] = []
    hits = predicted_total = truth_total = 0
    for heatmap, predicted_count, frame in zip(heatmaps, counts, truth_frames):
        truth_points = centres(frame)
        truth_count = len(truth_points)
        errors.append(float(predicted_count) - truth_count)
        if truth_count > 0:
            relative.append(abs(float(predicted_count) - truth_count) / truth_count)
        found = peaks(heatmap, floor=floor)
        if len(found):
            found = np.stack([found[:, 1], found[:, 0]], axis=1) * to_frame
        hits += _match(found, truth_points, TOLERANCE)
        predicted_total += len(found)
        truth_total += truth_count
    errors_array = np.asarray(errors, dtype=float)
    precision = hits / predicted_total if predicted_total else 0.0
    recall = hits / truth_total if truth_total else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return Counts(
        images=len(truth_frames),
        count_mae=round(float(np.abs(errors_array).mean()), 4),
        count_rmse=round(float(np.sqrt((errors_array**2).mean())), 4),
        count_bias=round(float(errors_array.mean()), 4),
        relative_error=round(float(np.mean(relative)) if relative else 0.0, 4),
        point_precision=round(precision, 4),
        point_recall=round(recall, 4),
        point_f1=round(f1, 4),
    )


def choose_floor(
    heatmaps: np.ndarray,
    counts: np.ndarray,
    truth_frames: list[frames_module.Frame],
    *,
    candidates=FLOOR_CANDIDATES,
) -> float:
    """Pick the heatmap threshold that locates fish best, on validation frames.

    Fitted, not chosen. Where a model puts its confidence depends on how it
    trained, so a threshold picked once by eye is a threshold picked for one
    run; this one is refitted for every run and never sees the test frames.
    """
    best, best_f1 = candidates[0], -1.0
    for candidate in candidates:
        f1 = score(heatmaps, counts, truth_frames, floor=float(candidate)).point_f1
        if f1 > best_f1:
            best, best_f1 = float(candidate), f1
    return best


# --------------------------------------------------------------------------
# Baselines that use no learning at all, so the network has something to beat.
# --------------------------------------------------------------------------


class MeanCount:
    """Predict the training mean count, spread flat over the frame.

    The floor any counter has to clear. It gets the average haul right by
    construction and every individual haul wrong, which is exactly the failure
    a fisheries regulator cares about.
    """

    def __init__(self) -> None:
        self.mean = 0.0

    def fit(self, images: np.ndarray, frames: list[frames_module.Frame]) -> "MeanCount":
        self.mean = float(np.mean([len(centres(f)) for f in frames]))
        return self

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        size = SIDE // STRIDE
        heatmaps = np.zeros((len(images), size, size), dtype=np.float32)
        counts = np.full(len(images), self.mean, dtype=np.float32)
        return heatmaps, counts


class BlobCount:
    """A classical blob counter: difference of Gaussians, then a threshold.

    No training beyond one scalar. Fish in this domain are small dark shapes on
    a lighter background, which is precisely what a difference-of-Gaussians
    filter responds to, so this is a fair non-learned competitor rather than a
    straw man.
    """

    def __init__(self, small: float = 1.0, large: float = 2.5) -> None:
        self.small = small
        self.large = large
        self.threshold = 0.0

    @staticmethod
    def _response(image: np.ndarray, small: float, large: float) -> np.ndarray:
        grey = image.astype(np.float32).mean(axis=2) / 255.0
        grey = ndimage.zoom(grey, 1.0 / STRIDE, order=1)
        response = ndimage.gaussian_filter(grey, small) - ndimage.gaussian_filter(grey, large)
        return np.maximum(-response, 0.0)

    def fit(self, images: np.ndarray, frames: list[frames_module.Frame]) -> "BlobCount":
        """Pick the one threshold that minimises count error on the training images."""
        responses = [self._response(np.asarray(image), self.small, self.large) for image in images]
        truths = np.array([len(centres(f)) for f in frames], dtype=float)
        best, best_error = 0.05, float("inf")
        for candidate in np.linspace(0.005, 0.2, 40):
            predicted = np.array(
                [float((r > candidate * r.max() if r.max() > 0 else r > 1).sum()) for r in responses]
            )
            error = float(np.abs(predicted / max(predicted.mean(), 1e-6) * truths.mean() - truths).mean())
            if error < best_error:
                best, best_error = candidate, error
        self.threshold = float(best)
        responses_at_best = [
            (r > self.threshold * r.max()).sum() if r.max() > 0 else 0 for r in responses
        ]
        mean_blobs = float(np.mean(responses_at_best)) or 1.0
        self.calibration = float(truths.mean() / mean_blobs)
        return self

    def predict(self, images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        heatmaps = []
        counts = []
        for image in images:
            response = self._response(np.asarray(image), self.small, self.large)
            mask = response > self.threshold * response.max() if response.max() > 0 else response > 1
            labelled, found = ndimage.label(mask)
            heatmap = np.zeros_like(response, dtype=np.float32)
            if found:
                positions = ndimage.center_of_mass(mask, labelled, range(1, found + 1))
                for row, column in positions:
                    heatmap[int(round(row)), int(round(column))] = 1.0
                heatmap = np.clip(ndimage.gaussian_filter(heatmap, 0.7) * 3.0, 0, 1)
            heatmaps.append(heatmap)
            counts.append(found * self.calibration)
        return np.stack(heatmaps), np.asarray(counts, dtype=np.float32)


def images_for(domain: str, frames_list: list[frames_module.Frame], side: int = SIDE) -> np.ndarray:
    """The cached pixels for a list of frames, in the same order."""
    array = cache.load(domain, side)
    positions = cache.index_of(domain)
    rows = [positions[(f.shard.name, f.row)] for f in frames_list]
    return np.asarray(array[rows])
