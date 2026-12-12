"""Fitting the two networks, with the validation part of the split kept apart.

Both loops follow the same discipline: the grouped split's ``validation`` part
chooses the stopping point and nothing else, the ``test`` part is not read
until the run is over, and the best state by validation score is the one
returned, so a late epoch that happens to overfit cannot be the thing that gets
measured.
"""

from __future__ import annotations

import numpy as np

from . import counting
from . import frames as frames_module
from . import robustness
from .nets import CatchNet, Schedule, SpeciesNet, to_tensor

try:
    import torch
    from torch import nn
except Exception:  # pragma: no cover
    torch = None  # type: ignore
    nn = None  # type: ignore

CATCH_SCHEDULE = Schedule(epochs=30, batch=8, learning_rate=2e-3)
SPECIES_SCHEDULE = Schedule(epochs=14, batch=48, learning_rate=3e-3)

#: One cell in about eighty-four holds a fish, measured over the training
#: frames, so an unweighted cross-entropy is minimised by answering "no fish"
#: everywhere. Positives are weighted up by roughly half that imbalance rather
#: than all of it: weighting by the full ratio buys recall by predicting fish
#: almost everywhere, and the heatmap's precision is what suffers.
POSITIVE_WEIGHT = 40.0

#: How much the count head's error counts against the heatmap's. Set so the two
#: terms are the same order of magnitude at the start of training; a sweep over
#: it is in the report.
COUNT_WEIGHT = 0.05


def _augment(images: np.ndarray, targets: np.ndarray, rng: np.random.Generator):
    """Flips and quarter turns, applied to image and target together.

    Nothing that changes how many fish there are, and nothing that changes
    their colour: a model for a camera with a fixed mount gains nothing from
    pretending the sea is purple.
    """
    if rng.random() < 0.5:
        images = images[:, :, ::-1]
        targets = targets[:, :, ::-1]
    if rng.random() < 0.5:
        images = images[:, ::-1, :]
        targets = targets[:, ::-1, :]
    turns = int(rng.integers(0, 4))
    if turns:
        images = np.rot90(images, turns, axes=(1, 2))
        targets = np.rot90(targets, turns, axes=(1, 2))
    return np.ascontiguousarray(images), np.ascontiguousarray(targets)


def train_catch(
    train_frames: list[frames_module.Frame],
    validation_frames: list[frames_module.Frame],
    *,
    domain: str = "water",
    side: int = counting.SIDE,
    width: int = 20,
    schedule: Schedule = CATCH_SCHEDULE,
    augment: bool = True,
    degradations=(),
    verbose: bool = False,
):
    """Fit the counter, returning the best state by validation count error.

    ``degradations`` lets a run be trained on deliberately spoiled frames. It
    is empty for the baseline run and populated for the experiment that asks
    whether training through the weather recovers what the weather costs.
    """
    torch.manual_seed(schedule.seed)
    rng = np.random.default_rng(schedule.seed)

    train_images = counting.images_for(domain, train_frames, side)
    train_targets = np.stack([counting.occupancy(f, side=side) for f in train_frames])
    train_counts = np.array(
        [len(counting.centres(f)) for f in train_frames], dtype=np.float32
    )
    validation_images = counting.images_for(domain, validation_frames, side)

    model = CatchNet(width=width)
    optimiser = torch.optim.Adam(model.parameters(), lr=schedule.learning_rate)
    steps = max(1, len(train_frames) // schedule.batch) * schedule.epochs
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)
    positive = torch.tensor(POSITIVE_WEIGHT)

    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_error = float("inf")
    best_floor = counting.PEAK_FLOOR
    history: list[dict] = []

    for epoch in range(schedule.epochs):
        model.train()
        order = rng.permutation(len(train_frames))
        losses: list[float] = []
        for start in range(0, len(order) - schedule.batch + 1, schedule.batch):
            rows = order[start : start + schedule.batch]
            images, targets = train_images[rows], train_targets[rows]
            if augment:
                images, targets = _augment(images, targets, rng)
            if degradations:
                chosen = degradations[int(rng.integers(0, len(degradations)))]
                images = robustness.apply(images, chosen, seed=int(rng.integers(0, 1 << 30)))
            x = to_tensor(np.ascontiguousarray(images))
            y = torch.from_numpy(np.ascontiguousarray(targets))
            n = torch.from_numpy(train_counts[rows])
            logits, predicted_count = model(x)
            located = nn.functional.binary_cross_entropy_with_logits(
                logits, y, pos_weight=positive
            )
            counted = nn.functional.l1_loss(predicted_count, n)
            loss = located + COUNT_WEIGHT * counted
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            cosine.step()
            losses.append(float(loss.item()))

        heatmaps, counts = predict_catch(model, validation_images)
        floor = counting.choose_floor(heatmaps, counts, validation_frames)
        scored = counting.score(
            heatmaps, counts, validation_frames, side=side, floor=floor
        )
        history.append(
            {"epoch": epoch, "loss": round(float(np.mean(losses)), 5),
             "validation_count_mae": scored.count_mae,
             "validation_point_f1": scored.point_f1,
             "fitted_peak_floor": floor}
        )
        # The count is the number the company would act on, so it chooses the
        # stopping point; the heatmap is reported alongside rather than traded
        # against it.
        if scored.count_mae < best_error:
            best_error = scored.count_mae
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_floor = floor
        if verbose:
            print(history[-1], flush=True)

    model.load_state_dict(best_state)
    model.eval()
    # Carried on the model so every later use -- test scoring, the degraded
    # frames, every edge variant -- uses the threshold this run fitted, rather
    # than silently falling back to the default.
    model.peak_floor = float(best_floor)
    return model, history


def predict_catch(model, images: np.ndarray, *, batch: int = 16):
    """Heatmaps as probabilities and counts, for a stack of images."""
    model.eval()
    heatmaps, counts = [], []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            x = to_tensor(images[start : start + batch])
            logits, count = model(x)
            heatmaps.append(torch.sigmoid(logits).numpy())
            counts.append(count.numpy())
    if not heatmaps:
        return np.zeros((0, 1, 1), dtype=np.float32), np.zeros(0, dtype=np.float32)
    return np.concatenate(heatmaps), np.concatenate(counts)


def train_species(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    validation_images: np.ndarray,
    validation_labels: np.ndarray,
    *,
    classes: int,
    width: int = 20,
    schedule: Schedule = SPECIES_SCHEDULE,
    verbose: bool = False,
):
    """Fit the species classifier, returning the best state by validation accuracy."""
    torch.manual_seed(schedule.seed)
    rng = np.random.default_rng(schedule.seed)

    model = SpeciesNet(classes, width=width)
    optimiser = torch.optim.Adam(model.parameters(), lr=schedule.learning_rate)
    steps = max(1, len(train_images) // schedule.batch) * schedule.epochs
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)

    # Several species are four times rarer than others. Weighting the loss by
    # inverse frequency stops the model buying accuracy by ignoring them, which
    # matters when the rare species are the regulated ones.
    counts = np.bincount(train_labels, minlength=classes).astype(float)
    weights = torch.from_numpy((counts.sum() / np.maximum(counts, 1)) ** 0.5).float()
    weights = weights / weights.mean()

    best_state = {k: v.clone() for k, v in model.state_dict().items()}
    best_score = -1.0
    history: list[dict] = []

    for epoch in range(schedule.epochs):
        model.train()
        order = rng.permutation(len(train_images))
        losses: list[float] = []
        for start in range(0, len(order) - schedule.batch + 1, schedule.batch):
            rows = np.sort(order[start : start + schedule.batch])
            images = train_images[rows]
            if rng.random() < 0.5:
                images = images[:, :, ::-1]
            x = to_tensor(np.ascontiguousarray(images))
            y = torch.from_numpy(train_labels[rows]).long()
            loss = nn.functional.cross_entropy(model(x), y, weight=weights)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            cosine.step()
            losses.append(float(loss.item()))

        predicted = predict_species(model, validation_images)
        accuracy = float((predicted == validation_labels).mean())
        balanced = _balanced_accuracy(validation_labels, predicted, classes)
        history.append(
            {"epoch": epoch, "loss": round(float(np.mean(losses)), 5),
             "validation_accuracy": round(accuracy, 4),
             "validation_balanced_accuracy": round(balanced, 4)}
        )
        if balanced > best_score:
            best_score = balanced
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if verbose:
            print(history[-1], flush=True)

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def predict_species(model, images: np.ndarray, *, batch: int = 64) -> np.ndarray:
    """Predicted class for each image."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(images), batch):
            x = to_tensor(images[start : start + batch])
            out.append(model(x).argmax(dim=1).numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=int)


def _balanced_accuracy(truth: np.ndarray, predicted: np.ndarray, classes: int) -> float:
    """Mean per-class recall, so a rare species counts as much as a common one."""
    recalls = []
    for label in range(classes):
        mask = truth == label
        if mask.any():
            recalls.append(float((predicted[mask] == label).mean()))
    return float(np.mean(recalls)) if recalls else 0.0
