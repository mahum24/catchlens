import numpy as np

from catchlens import counting, frames, train

from .conftest import needs_torch, needs_water

pytestmark = needs_torch


def test_augmentation_moves_image_and_target_together():
    rng = np.random.default_rng(0)
    images = np.zeros((1, 8, 8, 3), dtype=np.uint8)
    images[0, 1, 2] = 255
    targets = np.zeros((1, 8, 8), dtype=np.float32)
    targets[0, 1, 2] = 1.0
    for seed in range(12):
        rng = np.random.default_rng(seed)
        moved_images, moved_targets = train._augment(images, targets, rng)
        where_image = np.argwhere(moved_images[0, :, :, 0] == 255)[0]
        where_target = np.argwhere(moved_targets[0] == 1.0)[0]
        assert tuple(where_image) == tuple(where_target)


def test_augmentation_keeps_the_number_of_objects():
    rng = np.random.default_rng(3)
    targets = np.zeros((2, 16, 16), dtype=np.float32)
    targets[0, 3, 4] = targets[0, 9, 9] = targets[1, 1, 1] = 1.0
    images = np.zeros((2, 16, 16, 3), dtype=np.uint8)
    _, moved = train._augment(images, targets, rng)
    assert moved.sum() == targets.sum()


@needs_water
def test_the_positive_weight_matches_the_imbalance_in_the_real_data():
    """The weight is a claim about the data, so it is checked against the data."""
    split = frames.grouped_split("water", seed=0)
    grids = np.stack([counting.occupancy(f) for f in split["train"][:300]])
    positives = grids.sum()
    imbalance = (grids.size - positives) / max(positives, 1)
    # Deliberately below the full ratio, but the same order of magnitude.
    assert 0.25 * imbalance < train.POSITIVE_WEIGHT < imbalance


def test_balanced_accuracy_helper_matches_the_species_one():
    from catchlens import species

    truth = np.array([0, 0, 1, 1, 2])
    predicted = np.array([0, 1, 1, 1, 0])
    assert np.isclose(
        train._balanced_accuracy(truth, predicted, 3),
        species.balanced_accuracy(truth, predicted, 3),
    )


@needs_water
def test_a_short_run_fits_and_carries_its_fitted_threshold():
    split = frames.grouped_split("water", seed=0)
    model, history = train.train_catch(
        split["train"][:48], split["validation"][:24],
        width=8, schedule=train.Schedule(epochs=1, batch=8, learning_rate=2e-3),
    )
    assert len(history) == 1
    assert "fitted_peak_floor" in history[0]
    assert hasattr(model, "peak_floor")
    assert model.peak_floor in counting.FLOOR_CANDIDATES


@needs_water
def test_prediction_returns_probabilities_and_counts():
    split = frames.grouped_split("water", seed=0)
    frames_subset = split["test"][:6]
    images = counting.images_for("water", frames_subset)
    model, _ = train.train_catch(
        split["train"][:24], split["validation"][:12],
        width=8, schedule=train.Schedule(epochs=1, batch=8, learning_rate=2e-3),
    )
    heatmaps, counts = train.predict_catch(model, images)
    assert heatmaps.shape[0] == counts.shape[0] == len(frames_subset)
    assert heatmaps.min() >= 0.0 and heatmaps.max() <= 1.0
    assert (counts >= 0).all()
