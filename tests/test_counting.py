import numpy as np

from catchlens import counting

from .conftest import needs_water


def test_occupancy_marks_a_cell_for_every_fish(toy_frame):
    grid = counting.occupancy(toy_frame)
    assert grid.shape == (counting.SIDE // counting.STRIDE,) * 2
    assert set(np.unique(grid)).issubset({0.0, 1.0})
    # Three fish, each marking a plus-shaped neighbourhood of five cells.
    assert grid.sum() == 15


def test_a_blemish_is_not_counted_as_a_fish(toy_frame):
    assert len(counting.centres(toy_frame)) == 3


def test_a_frame_with_nothing_in_it_gives_an_empty_grid(toy_frame):
    empty = counting.occupancy(
        type(toy_frame)(
            **{**toy_frame.__dict__, "boxes": np.zeros((0, 4)), "categories": np.zeros(0, dtype=int)}
        )
    )
    assert empty.sum() == 0


def test_a_flat_map_has_no_peaks():
    assert len(counting.peaks(np.full((32, 32), 0.9, dtype=np.float32))) == 0


def test_a_single_bump_gives_a_single_peak():
    grid = np.zeros((32, 32), dtype=np.float32)
    grid[16, 16] = 1.0
    found = counting.peaks(grid)
    assert len(found) == 1
    assert tuple(found[0]) == (16.0, 16.0)


def test_two_separated_bumps_give_two_peaks():
    grid = np.zeros((32, 32), dtype=np.float32)
    grid[8, 8] = grid[24, 24] = 1.0
    assert len(counting.peaks(grid)) == 2


def test_matching_will_not_pair_two_predictions_to_one_fish():
    truth = np.array([[100.0, 100.0]])
    predicted = np.array([[101.0, 100.0], [102.0, 100.0]])
    assert counting._match(predicted, truth, counting.TOLERANCE) == 1


def test_matching_respects_the_tolerance():
    truth = np.array([[0.0, 0.0]])
    far = np.array([[counting.TOLERANCE + 5.0, 0.0]])
    assert counting._match(far, truth, counting.TOLERANCE) == 0


def test_perfect_predictions_score_perfectly_on_count(toy_frame):
    heatmaps = np.stack([counting.occupancy(toy_frame)])
    counts = np.array([3.0])
    scored = counting.score(heatmaps, counts, [toy_frame])
    assert scored.count_mae == 0.0
    assert scored.point_precision == 1.0


def test_the_count_and_the_heatmap_are_scored_separately(toy_frame):
    """A right total with the fish in the wrong places must not score as right."""
    wrong_places = np.zeros_like(counting.occupancy(toy_frame))
    scored = counting.score(wrong_places, np.array([3.0]), [toy_frame])
    assert scored.count_mae == 0.0
    assert scored.point_f1 == 0.0


@needs_water
def test_the_mean_baseline_locates_nothing():
    from catchlens import frames

    split = frames.grouped_split("water", seed=0)
    train_frames, test_frames = split["train"][:120], split["test"][:40]
    images = counting.images_for("water", train_frames)
    test_images = counting.images_for("water", test_frames)
    model = counting.MeanCount().fit(images, train_frames)
    scored = counting.score(*model.predict(test_images), test_frames)
    assert scored.point_f1 == 0.0, (
        "a constant prediction must not be able to score on localisation; "
        "it did, before the peak finder required a strict maximum"
    )
