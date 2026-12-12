import numpy as np

from catchlens import frames, species


def _frame(categories, boxes):
    import pathlib

    return frames.Frame(
        domain="deck", shard=pathlib.Path("data_train-00000.parquet"), row=0,
        image_id=1, split="train", width=640, height=640,
        boxes=np.asarray(boxes, dtype=float),
        categories=np.asarray(categories, dtype=int),
    )


def test_a_label_is_zero_based():
    assert species.label_of(_frame([1], [[0, 0, 10, 10]])) == 0
    assert species.label_of(_frame([19], [[0, 0, 10, 10]])) == 18


def test_the_largest_fish_decides_the_label():
    frame = _frame([3, 7], [[0, 0, 10, 10], [0, 0, 100, 100]])
    assert species.label_of(frame) == 6


def test_a_frame_with_no_fish_is_marked_as_such():
    assert species.label_of(_frame([], np.zeros((0, 4)))) == -1


def test_balanced_accuracy_ignores_how_common_a_class_is():
    truth = np.array([0] * 90 + [1] * 10)
    always_zero = np.zeros(100, dtype=int)
    assert species.score(truth, always_zero, classes=2)["accuracy"] == 0.9
    assert species.score(truth, always_zero, classes=2)["balanced_accuracy"] == 0.5


def test_a_class_never_predicted_is_counted():
    truth = np.array([0, 1, 2])
    predicted = np.array([0, 0, 0])
    assert species.score(truth, predicted, classes=3)["classes_never_predicted"] == 2


def test_the_worst_class_is_reported_not_averaged_away():
    truth = np.array([0, 0, 1, 1])
    predicted = np.array([0, 0, 0, 0])
    assert species.score(truth, predicted, classes=2)["worst_class_recall"] == 0.0


def test_the_majority_baseline_answers_with_the_commonest():
    images = np.zeros((10, 8, 8, 3), dtype=np.uint8)
    labels = np.array([2] * 7 + [5] * 3)
    model = species.MajorityClass().fit(images, labels)
    assert set(model.predict(images).tolist()) == {2}


def test_hand_features_are_the_promised_width_and_finite():
    images = np.random.default_rng(0).integers(0, 256, (3, 64, 64, 3), dtype=np.uint8)
    found = species.hand_features(images)
    assert found.shape == (3, 35)
    assert np.isfinite(found).all()


def test_hand_features_separate_two_obviously_different_images():
    dark = np.zeros((1, 64, 64, 3), dtype=np.uint8)
    bright = np.full((1, 64, 64, 3), 240, dtype=np.uint8)
    assert not np.allclose(species.hand_features(dark), species.hand_features(bright))


def test_the_class_names_match_the_class_count():
    assert species.CLASSES == len(frames.CLASS_NAMES["deck"]) == 19
